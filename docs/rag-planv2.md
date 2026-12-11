# Plan RAG pentru contextul comun al sesiunilor

> Designul memoriei conversațiilor (`/v1/conversations`). A pornit în versiunea cu cozi (tag `licenta-v1`: gateway → RabbitMQ → router → worker), unde sunt și planul de implementare pe pași și evaluarea cap-coadă prin cluster. Logica de memorie (`shared/memory/`, tabelele) e aceeași în router-ul portabil; fluxul de mai jos e cel de acum.

Pornit de la *Contextual Retrieval* (Anthropic, 2024): memorie de conversație comună tuturor modelelor, Postgres + pgvector, indexare asincronă. Mai multe versiuni de RAG, comparate pe același set de date. Contextualizarea cu LLM din articol nu s-a implementat (5).

---

## 1. Decizii de design

- **Unitatea de memorie e tura** (prompt + răspuns). „Documentul” din articol = tura; chunk-urile = bucățile răspunsului și ale conținutului lipit în prompt.
- **Chunking-ul depinde de structura textului, nu de categorie.** Un singur chunker, cu câte o strategie per tip de segment (proză, cod, log, formule, liste, tabele). Categoria se folosește doar la raportarea rezultatelor.
- **Starea stă doar în Postgres.** Toate serviciile rămân stateless și se scalează prin replici.
- **Un scriitor per tabelă.** Conversațiile (`moe_router/conversations.py`) scriu `turns` și `sessions` sincron, înainte de finalul răspunsului. Indexer-ul (`moe_router/indexing.py`) scrie `chunks`, asincron.
- **Clasificatorul vede doar prompt-ul curent.** Dacă rezultatul e ambiguu, sesiunea păstrează domeniul și complexitatea turei anterioare.
- **Contextul se construiește după alegerea modelului**, în bugetul lui de tokeni. Materialul (ture recente, candidați RAG) se adună înainte, în paralel cu clasificarea.
- **Numărul de ture recente rezultă din buget, nu e fix.** Se citesc ultimele 20 de ture, iar câte intră întregi depinde de modelul ales. Un model mic primește 2–3 ture și fragmente, unul mare poate primi toate cele 20. RAG-ul acoperă ce nu încape.
- **Routerul nu ține nimic în memorie între request-uri.** Toate turele stau permanent în `turns`, iar la fiecare request se citesc din Postgres doar cele necesare.
- **Indexezi o dată, evaluezi toate versiunile.** Toate reprezentările unui chunk (vectorul și termenii BM25) stau pe același rând, iar versiunea se alege prin configurare.
- **Fără prompt caching la generare:** fragmentele, fereastra glisantă, schimbarea modelului și replicile strică prefixul comun.
- **Fără rezumat al sesiunii și fără Redis.** Pe CPU, rezumatul concurează cu userii. Citirea sesiunii e un query de câteva ms. Ambele se reevaluează după măsurători sau după trecerea pe GPU.

---

## 2. Fluxul

**Sincron** (cât userul așteaptă), `POST /v1/conversations/{id}/messages {content}`:

1. Conversația e revendicată (`sessions.busy_until`, un singur request odată; altfel 409).
2. Citirea R1: `sessions` (starea de rutare) + ultimele `RAG_RECENT_TURNS_MAX` (20) ture, întregi. Tura curentă = ultima + 1.
3. În paralel (`asyncio.gather`):
   - **rutare de sesiune** (4.1) → domeniu și complexitate efective (doar la modelul `auto`)
   - **retrieval**, dacă sesiunea are ture: query-urile (4.4, 4.5), apoi R2 pe chunk-urile **tuturor turelor anterioare**, apoi dense + BM25 → RRF → deduplicare → `RAG_POOL` candidați (4.6), apoi R3 (conținutul celor din pool, cel mult 30 de rânduri)
4. Registry-ul alege modelul → `context_window`, `max_output_tokens` → turele recente care încap → filtrarea candidaților → asamblare (4.7).

R2 include și ultima tură: ea intră oricum întreagă, deci chunk-urile ei sunt scoase la asamblare, dar participă la deduplicare, iar o versiune veche a unui cod rescris în ultima tură cade din pool. R3 se face pe tot pool-ul, înainte de alegerea modelului, ca să ruleze în paralel cu clasificarea; costul e un query pe cel mult 30 de rânduri.
5. Routerul trimite contextul la serverul modelului (`/chat/completions`, JSON sau stream). Dacă modelul nu răspunde, contextul se reface pentru `default_model`.
6. Scrierea W1, într-o tranzacție: `INSERT turns`, `UPDATE sessions` (starea de rutare efectivă), un rând în `index_jobs`, eliberarea conversației. Se face **înainte** de finalul răspunsului (la stream, `data: [DONE]` e reținut până atunci), deci mesajul următor vede tura.

**Asincron** (indexer-ul, în `moe-router serve` sau ca proces separat, `moe-router index`):

7. Ia un job din `index_jobs` (`FOR UPDATE SKIP LOCKED`), citește tura, extrage header-ul, face chunking, embedding batch (bge-m3) și termeni BM25.
8. Scrierea W2: header-ul + `INSERT chunks`, într-o tranzacție, apoi jobul se șterge. Tura devine regăsibilă prin RAG.

O tură care încape în bugetul modelului ales intră integral în prompt. Altfel intră doar prin chunk-urile ei relevante. Aceeași tură poate fi întreagă pe un model mare și doar fragmente pe unul mic.

**Accesări ale DB per request:** revendicarea, R1 (sesiunea + ultimele 20 de ture), R2 (distanța și termenii chunk-urilor eligibile, fără vectori și fără conținut), R3 (conținutul fragmentelor alese), W1 (tura + jobul), plus W2 asincron.

**Robustețea indexării:** jobul și tura se scriu în aceeași tranzacție, deci nu se pierde nimic. Un job luat de un indexer mort revine după `MOE_ROUTER_INDEX_LEASE_SECONDS`; o tură care eșuează de `MEMORY_MAX_ATTEMPTS` ori rămâne în coadă cu eroarea, până la `moe-router index --reindex`. Indexarea e idempotentă: o tură indexată deja cu aceleași reguli și același model de embedding se sare.

---

## 3. Schema

Simplificată; schema exactă (plus `users`, `api_keys`, `index_jobs`) e în `src/database/migrations/versions/0001_initial.py`.

```sql
CREATE EXTENSION IF NOT EXISTS vector;   -- imaginea pgvector/pgvector:pg16

CREATE TABLE sessions (
    id                uuid PRIMARY KEY,
    user_id           uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title             text,
    domain            text,          -- starea de rutare efectivă
    domain_confidence real,
    complexity_score  real,
    busy_request      text,  busy_until timestamptz,   -- un singur request odată (2, pasul 1)
    created_at        timestamptz NOT NULL DEFAULT now(),
    last_activity_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE turns (
    id                   bigserial PRIMARY KEY,
    session_id           uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn                 int  NOT NULL,
    user_content         text NOT NULL,
    assistant_content    text NOT NULL,
    header               text,          -- completat de indexer
    header_from_answer   boolean NOT NULL DEFAULT false,   -- titlul „Topic” în loc de „Question” (4.2)
    model_id             text,
    predicted_domain     text,  predicted_complexity real,
    effective_domain     text,  effective_complexity real,
    inherited            boolean NOT NULL DEFAULT false,
    rag_variant          text,  recent_turns int,            -- diagnostic: cum s-a asamblat contextul
    retrieved_chunk_ids  bigint[],
    prompt_tokens        int,   completion_tokens int,
    created_at           timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, turn)
);

CREATE TABLE chunks (
    id               bigserial PRIMARY KEY,
    turn_id          bigint NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    session_id       uuid   NOT NULL,   -- copiat, ca filtrul să nu ceară JOIN
    turn             int    NOT NULL,
    ord              int    NOT NULL,
    source           text   NOT NULL CHECK (source IN ('prompt', 'response')),
    kind             text   NOT NULL CHECK (kind IN ('prose', 'code', 'log', 'math', 'list', 'table')),
    lang             text,                  -- limbajul, pentru kind = 'code'
    content          text   NOT NULL,
    content_hash     text   NOT NULL,       -- sha256 pe conținutul normalizat (4.6)
    tokens           int    NOT NULL,
    terms            text[] NOT NULL,       -- BM25 pe header + content
    embedding        vector(1024) NOT NULL, -- "Question: {header}\n{content}"
    embedding_model  text NOT NULL,
    chunker_version  text NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, turn, ord)
);
```

Fără HNSW: căutarea e mereu pe o singură sesiune, câteva sute de rânduri, deci comparația exactă e rapidă și deterministă.

`context_window` (registry-ul, altfel `max_model_len` raportat de vLLM) = valoarea **efectivă** de rulare (`--max-model-len` la vLLM, `num_ctx` la Ollama), nu maximul modelului. Include intrarea și ieșirea.

**Configurare** (`RetrievalSettings` în `src/shared/config.py`: fiecare câmp are variabila de mediu în `validation_alias` și valoarea implicită):

```
RAG_VARIANT=V0|V1|V2          # presetul (5)
RAG_CANDIDATES=50             # per metodă, înainte de fuziune
RAG_POOL=30                   # candidați păstrați după fuziune, înainte de filtrarea după model
RAG_TOP_K=10                  # fragmente maxime după filtrare
RAG_RECENT_TURNS_MAX=20       # câte ture citește R1; plafonul turelor întregi
RAG_RECENT_MAX_SHARE=0.6      # cât din buget pot ocupa turele recente; restul e pentru fragmente
RAG_LAST_TURN_MAX_SHARE=0.5   # cât poate ocupa ultima tură înainte de trunchiere
RAG_MAX_CHUNKS_PER_TURN=0     # 0 = fără limită
RAG_DEDUP=off|hash|near       # deduplicarea candidaților (4.6)
RAG_DEDUP_JACCARD=0.8         # pragul pentru aproape-duplicate
RAG_DENSE_QUERY_MAX_TOKENS=512  # query-ul dense pe prompt-uri fără proză (4.4)
RAG_NEIGHBOR_TURNS=1          # multi-hop: primele chunk-uri aduc începutul răspunsului din tura următoare
RAG_MIN_SIMILARITY=0.46       # pragul per fragment (bge-m3); RAG_GATE_SIMILARITY: pragul pe toată sesiunea
```

---

## 4. Componente

### 4.1 Rutarea de sesiune

1. **Prompt scurt** (≤ `SHORT_PROMPT_MAX_WORDS`, 3 cuvinte) și sesiunea are stare → moștenește domeniul și complexitatea, fără clasificator. Fără liste de expresii: regula nu depinde de limbă.
2. Altfel clasifică **doar prompt-ul curent**.
3. **Domeniu ambiguu** (probabilitate maximă < 0.5 sau diferența dintre primele două < 0.15) → moștenește **ambele** valori.
4. Prima tură a sesiunii → rezultatul clasificatorului, fără moștenire.

Pragurile stau în `RouterSettings`. Valorile prezise, cele efective și `inherited` se salvează pe tură.

Motivul: clasificatoarele au fost antrenate pe prompt-uri individuale, iar pe „continua” clasificatorul de domeniu a dat `summarization` cu 0.91. Regula 1 acoperă cazurile în care clasificatorul e greșit cu încredere mare, regula 3 pe cele în care distribuția e plată.

**Prompt-urile lungi** (`router/classifier_input.py`, `CLASSIFIER_INPUT`): un clasificator Laya citește `max_len` = 512 tokeni, din care până la 256 sunt întrebarea și opțiunile, deci din prompt ~248. Laya păstrează **începutul** unui prompt mai lung, fără avertisment: la „<articol> … Rezumă textul de mai sus” clasificatorul vede doar articolul. Cu `edges` (implicit), un prompt care încape rămâne neschimbat, iar unul mai lung devine primul și/sau ultimul paragraf scurt (≤ 60 de tokeni, adică cererea, de obicei) + începutul restului. Fără paragraf scurt la capete: începutul + „[…]” + finalul. Regula folosește doar forma (linii goale, lungimea paragrafelor), deci nu depinde de limbă. `POST /v1/route` arată ce a primit clasificatorul (`classifier_input`): `full`, `edges` sau `cut` (`CLASSIFIER_INPUT=raw`).

Măsurat cu `research/classifier_eval/long_prompts.py` (13 cereri, documente text / cod / log de 200–2000 de tokeni, cererea la început sau la final): 81% → 97% domeniu corect; pe documente text cu cererea la final 42% → 94%; fără pierderi cu cererea la început; latența scade (~670 față de ~950 ms). `predict_long` din Laya (ferestre suprapuse) a dat 69%: fereastra cea mai sigură e una de document, nu cea cu cererea.

### 4.2 Header-ul turei (`extract_question`)

Text lipit în fața chunk-ului înainte de embedding și BM25. Un singur vector per chunk.

1. Prompt-ul se separă în proză și conținut lipit (cod, log-uri), cu segmentarea din 4.3.
2. Proza are ≤ 150 de tokeni → proza întreagă. Așa, majoritatea prompt-urilor trec neschimbate.
3. Proza are > 150 de tokeni → întâi propozițiile cu `?`, apoi cele de la final spre început, până la ~150 de tokeni, păstrate în ordinea originală.
4. Fără proză → prima propoziție din răspuns.

Header-ul se pune pe toate chunk-urile turei. Proza scurtă a userului (≤ 150 de tokeni) nu produce chunk-uri proprii, pentru că e deja header-ul. Proza lungă produce și chunk-uri (4.3). Dacă top-k e dominat de o singură tură, se activează `RAG_MAX_CHUNKS_PER_TURN`.

Header-ul **nu** intră în `chunks.content`. Se salvează o dată, în `turns.header`, și se folosește:

- la indexare, în textul din care se calculează `embedding` și `terms`
- la asamblare, ca **titlu al grupului de fragmente** din tura respectivă (4.7), ca modelul să știe la ce cerere răspundeau fragmentele. Dacă header-ul vine din răspuns (pasul 4), titlul e marcat `Subiect:` în loc de `Întrebare:`, ca modelul să nu-l atribuie userului.

### 4.3 Chunking

**Principiul: tăierea depinde de structura textului, nu de categoria conversației.** Un singur chunker, cu câte o strategie pentru fiecare **tip de segment**. Categoria nu se folosește la chunking, pentru că:

- e o predicție pe prompt, poate fi greșită sau moștenită, iar chunking-ul se face pe răspuns
- turele amestecă tipuri de conținut (o tură de `math` cu cod Python, una de `coding` cu proză explicativă)
- proza se taie la fel în toate categoriile, deci regulile per categorie s-ar duplica
- un singur `chunker_version` descrie complet tăierea, deci diferențele dintre categorii la evaluare vin din RAG, nu din chunker

Categoria se folosește doar la evaluare, pentru rezultatele per categorie (`turns.effective_domain`).

**Ce se face chunk-uri:**

| Partea turei | Rezultat |
|---|---|
| proza userului ≤ 150 de tokeni | doar header (4.2) |
| proza userului > 150 de tokeni (un articol de rezumat, un text de tradus sau de reformulat) | header (selecția) **și** chunk-uri, `source = 'prompt'` |
| cod, log, formule, tabele lipite de user | chunk-uri, `source = 'prompt'` |
| răspunsul asistentului | chunk-uri, `source = 'response'` |

Fără regula pentru proza lungă, la `summarization`, `translation` și `text-rewrite` textul original n-ar fi indexat, iar o întrebare ulterioară despre el n-ar avea ce găsi.

**Pasul 1: segmentarea** (`segment(text) -> list[Segment]`, cu `kind`, `text` și `lang` pentru cod):

Structura Markdown vine de la un parser CommonMark (`markdown-it-py`, plus `mdit-py-plugins` pentru formule), adică aceeași citire pe care o face o interfață de chat. Fără regex-uri scrise de mână și fără liste de cuvinte:

| Tip | Cum se recunoaște |
|---|---|
| `code` | blocuri cu fence (` ``` ` / `~~~`, închise sau nu; `lang` = ce urmează după fence). Fără fence: după **forma** liniilor, grupuri de ≥ 3 linii: se termină în `{` / `}` (sau `;` pe o linie scurtă ori cu simboluri), indentate, cu multe simboluri `{}()[];=<>`, sau cu primul cuvânt scris cu majuscule (SQL) |
| `log` | după formă, grupuri de ≥ 3 linii: timestamp sau `[TAG]` la început, referințe `fișier:linie` (`main.py:42`, `List.jsx:12:15`, `"main.py", line 42`), nume de excepții (`ValueError:`, `java.lang.NullPointerException:`), coloane aliniate cu spații (`kubectl describe`, pytest) |
| `math` | blocuri `$$ ... $$` și `\[ ... \]` |
| `table` | tabelele recunoscute de parser |
| `list` | listele recunoscute de parser |
| `prose` | restul, cu titlurile păstrate ca limite de secțiune |

Regulile de formă nu depind de limbajul de programare. Detectarea fără fence se aplică pe prompt **și**, ca rezervă, pe proza din răspuns, pentru modelele mici care uită uneori fence-urile. Un bloc de cod nerecunoscut (de exemplu câteva linii `import`, fără simboluri) ajunge în `prose`: e indexat la fel, doar tăiat mai puțin precis.

**Pasul 2: tăierea**, doar pentru segmentele de peste `MAX_TOKENS=400`. Cele mai mici rămân întregi. Fiecare tip are un `Splitter` (`split(segment, max_tokens) -> list[str]`):

| Tip | Splitter |
|---|---|
| `prose` | titluri, apoi paragrafe, apoi propoziții |
| `code` | după indentare, în orice limbaj: o unitate începe la o linie neindentată de după o linie goală (funcție, clasă, bloc), deci decoratorii și comentariile de deasupra rămân cu definiția. O unitate prea mare se taie la fel un nivel de indentare mai jos (metodele unei clase), apoi pe linii goale, linii, tăiere brută |
| `log` | pe linii, păstrând finalul împreună (excepția și ultimele cadre) |
| `list` | între elemente, niciodată în interiorul unui element |
| `math`, `table` | atomic: nu se taie, chiar dacă depășesc ușor limita |

Un tip nou (de ex. diagrame Mermaid) înseamnă un splitter nou, fără modificări în rest.

**Pasul 3: normalizarea.** Bucățile sub `MIN_TOKENS=50` se lipesc de următoarea (ultima de precedenta). O bucată lipită primește tipul ne-proză cel mai mare din ea. Efectul dorit: „Iată funcția:” ajunge împreună cu codul pe care îl introduce. `MAX_TOKENS` e o țintă, nu o limită absolută.
- **`count_tokens`**: un singur tokenizer de referință (familia Qwen, prin `tokenizers`), folosit la chunking, `tokens` și buget.
- **`chunker_version`**: se schimbă la orice modificare a constantelor. Invariant testat: concatenarea chunk-urilor reproduce textul original.

### 4.4 Embedding-uri

bge-m3 (1024 dimensiuni, multilingv), prin orice endpoint OpenAI-compatibil `/embeddings` (vLLM, TEI, Ollama `/v1`; `EMBEDDING_URL`), cu un apel batch per tură. Harness-ul de evaluare folosește `/api/embed` din Ollama (`research/rag_eval/ollama_embedding.py`).

**Query-ul dense** (`build_dense_query`):

1. Prompt-ul are proză → aceleași reguli ca header-ul (4.2, pașii 1–3). Un traceback lipit lângă o întrebare nu diluează vectorul.
2. Prompt-ul n-are proză (doar o eroare, un log sau cod) → tot prompt-ul dacă are ≤ `RAG_DENSE_QUERY_MAX_TOKENS` (512), altfel **ultimii** 512 tokeni. La un traceback, excepția și cadrul în care a apărut sunt la final, iar începutul e partea cea mai puțin utilă.

Trunchierea se face în cod, cu `count_tokens`, înainte de apel. Ollama trunchiază automat textele prea lungi, dar de la final, adică exact excepția. Comportamentul parametrului `truncate` se verifică pe versiunea folosită.

Embedding-ul query-ului e apelat la fiecare mesaj. Dacă bge-m3 (~1.2 GB) stă pe același Ollama ca modelele de generare (local, pe CPU), se setează `keep_alive` și `OLLAMA_MAX_LOADED_MODELS` astfel încât să nu scoată modele de generare din memorie.

### 4.5 BM25

În Python, per sesiune, pe `terms` precalculate. IDF-ul se calculează pe chunk-urile eligibile. Query-ul BM25 = **tot prompt-ul**, inclusiv codul sau traceback-ul lipit.

Analizorul (comun pentru indexare și căutare): litere mici, diacritice normalizate, `snowballstemmer` pentru română, identificatorii păstrați și despărțiți (`create_access_token` → `create_access_token`, `create`, `access`, `token`). Comenzile LaTeX (`\frac`, `\sum`, acolade) se ignoră, iar variabilele și cuvintele din formule rămân.

`ts_rank` din Postgres nu e BM25 și nu se folosește.

### 4.6 Fuziune și deduplicare

R2 e un singur query pe chunk-urile sesiunii, fără ultima tură: întoarce `id, turn, ord, tokens, terms, content_hash` și distanța `embedding <=> :q`, fără vectori și fără conținut. Clasamentul dense și BM25 se fac în Python pe același rezultat.

RRF: `scor = Σ 1 / (60 + rang)` peste top `RAG_CANDIDATES` din fiecare metodă, apoi deduplicarea id-urilor (același chunk din ambele liste), apoi deduplicarea de conținut, apoi top `RAG_POOL`. Lista e mai lungă decât `RAG_TOP_K` pentru că o parte din candidați se elimină după alegerea modelului (4.7).

**Deduplicarea de conținut.** Contextul asamblat nu se salvează niciodată: pe tură se salvează doar prompt-ul original și răspunsul. Duplicatele apar din conținutul turelor. Modelul rescrie codul întreg cu o modificare, sau userul relipește același fișier ori traceback. Turele sunt legitime și se păstrează, iar problema se tratează la căutare, unde versiunea veche nu trebuie să ajungă la model în locul celei noi.

- `hash`: dintre candidații cu același `content_hash`, rămâne cel din tura cea mai nouă. Normalizarea dinaintea hash-ului: spațiile de la final de linie eliminate, terminatorii de linie unificați, liniile goale consecutive comprimate.
- `near`: `hash`, plus eliminarea unui candidat a cărui similaritate Jaccard pe `terms` față de un candidat **mai nou**, deja păstrat, depășește `RAG_DEDUP_JACCARD`. Termenii sunt deja în memorie pentru BM25, iar vectorii nu ies din DB. E o variantă simplă de MMR (*Maximal Marginal Relevance*).
- La scor RRF egal câștigă tura mai nouă.

### 4.7 Asamblarea în buget

```
disponibil = context_window − max_output_tokens − system − prompt curent − 10%
```

`build_messages` e o funcție pură, cu pașii:

1. **Ultima tură**, garantată. Dacă depășește `RAG_LAST_TURN_MAX_SHARE × disponibil`, răspunsul se trunchiază cu `[…]` (și prompt-ul, dacă singur e prea lung). O ultimă tură tăiată **nu** contează ca inclusă întreagă la pasul 3: chunk-urile ei, cu excepția celor deja în partea păstrată, pot intra ca fragmente. „Explică funcția X” după un fișier lipit găsește chunk-ul cu X, chiar dacă era în partea tăiată. De aceea retrieval-ul rulează de la prima tură anterioară, nu de la a doua; embedding-ul (~100–200 ms) e oricum în paralel cu clasificarea.
2. **Turele recente**, din cele citite de R1, de la cea mai nouă spre cea mai veche, doar întregi, cât timp totalul rămâne sub `RAG_RECENT_MAX_SHARE × disponibil`. Cea mai veche tură inclusă e **granița**.
3. **Filtrarea candidaților:** se elimină chunk-urile din turele incluse întregi și cele aproape identice (Jaccard pe `terms`) cu chunk-uri din turele incluse, de ex. o versiune veche a unei funcții rescrise recent. Apoi `RAG_MAX_CHUNKS_PER_TURN` și top `RAG_TOP_K`.
4. **R3:** conținutul pentru candidații rămași.
5. **Fragmentele**, în ordinea RRF, în bugetul rămas (`disponibil` − turele recente). Costul unei ture regăsite = header-ul ei (o dată per tură) + chunk-urile alese. Un chunk care nu încape se sare.
6. **Spațiul rămas** (puțini candidați, sesiune scurtă): se adaugă ture mai vechi întregi, din cele citite de R1, cât încap. Fragmentele din turele adăugate se scot, iar spațiul eliberat se refolosește.

Consecințe:

- **Model mare, sesiune ≤ 20 de ture care încape:** toate turele întregi, fără fragmente.
- **Model mare, sesiune lungă:** ultimele 20 de ture întregi, plus fragmente din turele mai vechi.
- **Model mic:** câteva ture întregi, plus fragmente din tot restul sesiunii.

Dacă prompt-ul curent singur depășește bugetul: se încearcă `default_model`, apoi eroare 400 (`context_length_exceeded`). Escaladarea la un model cu fereastră mai mare din același domeniu e o extensie posibilă (8).

Ordinea mesajelor, cronologică:

```
system      instrucțiuni: „răspunde în limba utilizatorului”,
            „pune orice cod în blocuri ``` cu numele limbajului”
system      fragmente regăsite, grupate pe tură:
              [tura N] Întrebare: {header}      (sau Subiect: {header}, 4.2)
                {chunk}  [...]  {chunk}         ([...] între bucăți neconsecutive)
user/asst   turele recente, în ordine cronologică
user        prompt-ul curent
```

Pe tură se salvează numărul de ture întregi, id-urile fragmentelor și top-k-ul efectiv. Pe modelele mici, top-k-ul efectiv e mai mic decât `RAG_TOP_K`.

---

## 5. Versiuni

| | Dense | BM25 |
|---|---|---|
| V0: doar ture recente | | |
| V1: RAG simplu | ✓ | |
| V2: hibrid | ✓ | ✓ |

Versiunile sunt **preseturi cu nume** peste `RetrievalSettings`, definite într-un singur loc (`src/shared/memory/presets.py`). Același cod rulează toate versiunile, doar cu altă configurare. Implicit: V2, top-k 10, cu vecinii din tura următoare și pragul de similaritate 0.46 (măsurate cu `research/rag_eval/`).

**Abandonate:** V3–V5 din plan (un context de 1–2 propoziții generat de un LLM mic pentru fiecare chunk, plus un reranker cross-encoder). Contextualizarea ar fi rulat doar offline și ar fi costat un apel LLM per chunk; header-ul turei (4.2) ține loc de context, iar regulile deterministe (vecinii, pragul) au acoperit multi-hop-ul.

Axe transversale: top-k ∈ {5, 10, 20}.

Ablații: fără header (V1a) vs header extras vs trunchiere naivă; query dense pe prompt întreg vs întrebarea extrasă; pe prompt-urile fără proză, `RAG_DENSE_QUERY_MAX_TOKENS` 256 / 512 / 1024 vs fără dense (doar BM25); `RAG_MAX_CHUNKS_PER_TURN` 0 vs 2; `RAG_RECENT_MAX_SHARE` 0.4 / 0.6 / 0.8; număr de ture recente fix (4) vs rezultat din buget; `RAG_DEDUP` off / hash / near; header ca titlu de grup on/off; moștenirea în rutare on/off.

---

## 6. Evaluare

**Set de date:** 20–40 de sesiuni a câte 10–20 de ture, generate cu un model mare și verificate manual, din **toate categoriile** catalogului, nu doar coding. Sesiunile de `summarization`, `translation` și `text-rewrite` conțin texte lungi lipite de user, iar cele de `math` conțin formule LaTeX. 5–10 întrebări de test per sesiune, despre ture **vechi**: din afara ultimelor 20 sau care nu încap întregi pe modelul mic. Câteva sesiuni trebuie să aibă peste 20 de ture, ca RAG-ul să fie testat și pe modelul mare. Tipuri: semantice, cu termeni exacți, ambigue, cu cod sau log lipit înainte, doar o eroare sau un traceback (fără text, cu gold pe tura care conținea codul cu problema), RO și EN. Turele de bază includ cod lipit înaintea întrebării și prompt-uri doar cu log. Unele sesiuni conțin cod rescris de mai multe ori, cu întrebări despre versiunea curentă: gold e citatul din **ultima** versiune, iar un hit pe o versiune veche se numără separat, ca „versiune depășită în top-k”.

**Etichete gold:** tura + un **citat** din text, nu id-uri de chunk. Harness-ul mapează citatul pe chunk-uri, deci etichetele rămân valide când se schimbă `chunker_version`. Hit = cel puțin un chunk gold în top-k.

**Metrici:**
- căutare: Recall@k, MRR, ture distincte în top-k, versiuni depășite în top-k
- **prezența în context**, per model: informația gold a ajuns la model, fie pentru că tura gold a intrat întreagă, fie pentru că un chunk gold a intrat ca fragment. Recall@k măsoară căutarea, independent de model; prezența în context măsoară căutarea + bugetul
- cap-coadă: LLM-judecător 1–5 (verificat manual pe un eșantion), tokeni de context, ture întregi vs fragmente, top-k efectiv
- formatare: procentul de răspunsuri cu fence-uri corecte, per model
- **toate metricile de căutare și cap-coadă se raportează și per categorie** (`effective_domain`) și per tip de chunk găsit (`kind`), ca să se vadă unde RAG-ul funcționează slab
- latență pe etape: R1, embedding, dense, BM25, fuziune, generare
- indexare: timp per tură
- rutare: acuratețe pe conversații de mai multe ture, cu și fără moștenire

**Harness offline** (principalul mod de evaluare, `research/rag_eval/run.py`): apelează direct funcțiile din `src/shared/memory/`, fără Postgres și fără router. Doar R2 diferă: distanța cosinus se calculează în Python, cu aceeași formulă ca pgvector (query-ul SQL e acoperit de testele pe Postgres). Embedding-urile se cache-uiesc pe disc, deci o rulare nouă embed-uiește doar ce e nou. Indexează o dată toate reprezentările și rulează preset × top-k × ablație × model (mic / mare, prin `context_window`). Rezultatele includ lungimea sesiunii și tipul întrebării. Setul de date e în YAML (`research/rag_eval/data/sessions/`), câte un fișier per conversație, ca textele lungi și codul să rămână lizibile la verificarea manuală.

**Cap-coadă** (răspunsurile modelelor judecate de un LLM, o rulare prin clusterul cu cozi): `answer_eval.py`, `cluster_eval.py` la tag-ul `licenta-v1`.

---

## 7. Unde e fiecare parte

Planul de implementare pe pași (gateway, worker, serviciul `memory` pe RabbitMQ) e la tag-ul `licenta-v1`. În router-ul portabil:

| Parte | Cod |
|---|---|
| tabelele, migrarea | `src/database/` (`0001_initial.py`) |
| fluxul unui mesaj (2), revendicarea, W1 | `src/moe_router/conversations.py` |
| rutarea de sesiune (4.1), prompt-urile lungi | `src/router/session_routing.py`, `src/router/classifier_input.py` |
| indexarea (W2), coada `index_jobs` | `src/moe_router/indexing.py` |
| header, segmentare, chunking, BM25, embedding-uri, retrieval, asamblare, preseturi | `src/shared/memory/` |
| setul de date, harness-ul, rapoartele | `research/rag_eval/` |

---

## 8. Limitări

- **Mesaje simultane în aceeași conversație:** al doilea primește 409 (`conversation_busy`) până se termină primul.
- **Un prompt ambiguu la schimbarea subiectului** rămâne pe domeniul vechi până la primul prompt clar.
- **Întrebările foarte vagi în sesiuni lungi** depind doar de turele recente (nu există rezumat).
- **Plafonul de 20 de ture întregi** se aplică și pe modelele mari. Turele mai vechi intră doar prin fragmente, chiar dacă ar încăpea.
- **Modelele mici pot omite fence-urile.** Codul nerecunoscut ajunge în chunk-uri `prose`, cu o tăiere mai puțin precisă.
- **Formulele:** căutarea semantică pe LaTeX e slabă cu un model de embedding general. Întrebările despre calcule se bazează mai mult pe proza din jurul formulelor.
- **Traducerile:** originalul și traducerea sunt în limbi diferite. bge-m3 le leagă, dar BM25 nu.
- **IDF zgomotos** în sesiunile scurte. Recall-ul se raportează în funcție de lungimea sesiunii.
- **Tokenizer de referință unic**, compensat prin marja de 10%.
- **Detectarea codului fără fence** e euristică, testată pe setul de date, nu pe cazul general.
- **Prompt-uri lungi la clasificator:** `edges` găsește cererea doar la capete și doar dacă e despărțită de document printr-o linie goală. O cerere în mijloc sau lipită de text intră în rezerva început + final. Complexitatea iese `high` la aproape orice prompt lung (77–100% în test), indiferent de cerere.
- **Prompt-ul prea lung pentru modelul ales** trece doar la `default_model`, chiar dacă alt model din catalog l-ar primi. Extensie: escaladarea la un model cu context mai mare din același domeniu.
- **Diferențe față de articol:** corpusul e o sesiune, datele amestecă cod cu text în română, iar în locul contextului generat de LLM chunk-ul primește header-ul turei.
---

## 9. De implementat în viitor

### 9.1 Întrebarea separată de atașamente (odată cu interfața)

**Ideea:** interfața are două câmpuri: unul pentru întrebare și unul pentru fișiere / text lung. `POST /v1/conversations/{id}/messages` primește `content` (întrebarea) și un câmp opțional `attachments: [{name, content}]`. Structura vine de la utilizator, deci nu mai trebuie ghicită din text.

**Ce se simplifică atunci când cererea are atașamente:**

| Unde | Acum (euristic) | Cu atașamente |
|---|---|---|
| `classifier_input.py` (`edges`) | caută cererea într-un paragraf scurt de la capete | clasificatorul primește întrebarea + începutul fișierului |
| `build_dense_query` (`header.py`) | `prose_of` + `select_sentences` | embedding direct pe întrebare |
| Header-ul chunk-urilor (`extract_question`) | proza prompt-ului, altfel prima propoziție din răspuns | întrebarea + numele fișierului |
| Fragmentele din context | fără sursă | cu sursa („din `config.py`”) |

Rezolvă limitarea din secțiunea 8 despre prompt-urile lungi la clasificator: cererea nu mai trebuie găsită la capetele documentului.

**Segmentarea rămâne, ca fallback:**

- utilizatorii tot vor lipi traceback-uri și cod în câmpul de întrebare;
- clienții API (scripturi, `rag_eval`, clienți compatibili OpenAI) trimit doar textul, deci `attachments` e opțional;
- chunking-ul (`chunking.py`) folosește `segment()` ca să nu taie blocurile de cod. E nevoie de el și pentru fișierele atașate.

Regula din router: cu `attachments`, întrebarea = `content` și documentul = atașamentele, fără euristici; fără ele, comportamentul de acum.

**De decis la implementare:**

- **Stocarea:** atașamentele separat de `turns.user_content` (tabel nou sau coloană JSON), nu serializate în text cu delimitatori pe care segmentarea ar trebui apoi să-i parseze.
- **Bugetul:** întrebarea intră mereu întreagă, iar fișierele întregi doar dacă încap. Altfel sunt indexate imediat și intră prin RAG chiar în tura curentă (acum retrieval-ul caută doar în turele anterioare, `before_turn = next_turn`).
- **Routerul** reconstruiește mesajul pentru model: întrebarea + fișierele cu numele lor (de ex. `<file name="x.py">…</file>`).

**Atinge:** `moe_router/conversations.py` (corpul cererii, `retrieve`, asamblarea), schema turelor + migrare, `router/classifier_input.py`, `shared/memory` (`header.py`, `chunking.py`), `moe_router/indexing.py` (chunking per fișier).
