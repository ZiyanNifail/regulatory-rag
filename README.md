# RegRadar: ask US federal rules and proposals

Ask what new US rules and proposed rules say and get an answer that links to each Federal Register document, with its agencies, its effective date and its comment deadline.

**Live:** https://regradar.nifail-rag.workers.dev

It follows six topics: artificial intelligence (federal documents say "super intelligence" since October 2026), cybersecurity incident reporting, consumer data privacy, anti-money laundering, export controls on semiconductors, and climate disclosure. Questions to try:

- What recent rules affect how companies report cybersecurity incidents?
- Summarise the newest proposed rules on artificial intelligence and their comment deadlines.
- Which agencies proposed changes to anti-money laundering requirements, and what do they require?
- What do recent export control rules say about advanced semiconductors?

This is a demo of retrieval over public documents. It is **not legal advice**: check the official edition on [govinfo.gov](https://www.govinfo.gov/app/collection/fr) before relying on any of it.

## How it works

```mermaid
flowchart LR
    subgraph daily [GitHub Actions, daily, Python]
        A[Federal Register API] --> B[Split the full text] --> C[Embed with bge-m3]
    end
    C --> D[(Postgres with pgvector and full-text search)]
    subgraph worker [Cloudflare Worker, TypeScript]
        U[Page] --> W[Embed the question] --> S[One SQL search] --> M[Hosted language model] --> U
    end
    S <--> D
```

- **Search by meaning and by words.** The SQL function `federal_register_chunks_search` ranks passages both ways, takes the top 24 of each and fuses the two rankings (reciprocal rank fusion, k = 60). Any word of the question may match, except words that more than a quarter of the index contains, such as "rule". A passage that has more of the question's words ranks higher; `ts_rank_cd` settles ties.
- **At most three passages per document**, so that one long rule cannot fill the results.
- **Passages that are not close enough are dropped**, including those found only by their words. The exception is a passage that holds an identifier from the question, such as a document number or a CFR section. If nothing is left, the page says so and no answer is written.
- **Dates come from the register's own record**, not from the model reading the text. The page and the model both get the type, all agencies, the publication date, the effective date and the comment deadline. The record also gives some proposals an effective date, which is really their publication or comment date, so it is ignored, as is one far before publication. The record holds one effective date at most, so the model also gets the printed "DATES" section (up to 500 characters), and the page says when that names more dates. Whether a comment period is still open is judged by the date in Washington.
- **A question for the newest documents** ("newest", "latest", "most recent") takes the twelve most relevant documents, orders them by date and uses the first eight. If it says "proposed rules" or "final rules", only that type is searched, unless you set the type filter yourself.
- **Filters** by agency, type and year offer only values that are in the index. A document from several agencies is found under each of them.
- **Answers** come from low-cost hosted models on Cloudflare Workers AI and are streamed. They are told to use only the passages found and to cite each one.
- **The folder's tabs are the topics of the index.** A question lands in the file of the topic it names first. The list is in `worker/public/files.js`: change it together with `TOPICS` in `app/sources.py`.

### What is indexed

- Rules and proposed rules of the last 120 days that match a topic, up to the newest 100 per topic. On 23 December 2026 that was 149 documents. Older documents are removed at the end of each successful run, which keeps the index small.
- The full text, split into passages of up to 1,300 characters. These documents can run to a thousand pages, so a long one is **trimmed**: the index keeps its first 12 passages and those that mention one of its topics, at most 120. `metadata.trimmed` records this, and the model is told that it sees only part of the document. In a sample of 44 documents all but one were trimmed.
- By that sample, 149 documents make about 4,200 passages, or about 30 MB in Postgres with its indexes.

### Daily updates

Each run lists the last 120 days and reads the documents that are not indexed yet, plus everything from the week before the newest indexed document. A failed or missed run therefore loses nothing. A passage is embedded again only when its text changes, not when its dates or other details do.

If a document's text cannot be fetched after several tries, the run finishes the others and then fails with that document's number. It is never indexed from its summary alone. Only a document that has no full text at all is indexed from its summary.

## Data source and licence

- [FederalRegister.gov API](https://www.federalregister.gov/reader-aids/developer-resources/rest-api). No key is needed.
- Federal Register documents are works of the US government and are not subject to copyright, so they may be reused, also commercially. This project does not use the logos of NARA or the Office of the Federal Register and is not affiliated with or endorsed by them.
- FederalRegister.gov is not the official legal edition. The official one is on [govinfo.gov](https://www.govinfo.gov/app/collection/fr).

## Set it up yourself

You need a [Supabase](https://supabase.com) project, a [Cloudflare](https://dash.cloudflare.com) account and Node 24.

1. **Database.** Run `db/schema.sql` in the Supabase SQL editor. It creates the table, the read functions the site uses, a daily count of questions, and a role named `rag_ingest` that can write to this table. Give that role a login and a password of your own:
   `alter role rag_ingest login password '...';`
2. **Index.** Add these repository secrets on GitHub, then run the workflow "Update the index" from the Actions tab. It also runs from Tuesday to Saturday at 01:30 UTC, after each US weekday's edition. GitHub pauses scheduled workflows in a public repository after 60 days without a commit; the Actions tab then shows a button to turn them on again.
   - `DATABASE_URL`: the session pooler connection string (port 5432) for `rag_ingest`, in the form `postgresql://rag_ingest.<project-ref>:<password>@<pooler host>:5432/postgres`
   - `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`: the token needs the permissions "Workers AI: Read" and, to deploy from GitHub, "Workers Scripts: Edit" and "Account Settings: Read"
   - `CLOUDFLARE_AI_TOKEN`: optional, a second token with only "Workers AI: Read". The workflow then uses it instead, so that a job that installs Python packages cannot deploy
3. **Site.** Put your project's address in `SUPABASE_URL` in `worker/wrangler.jsonc`, then:

   ```bash
   cd worker
   npm ci
   npx wrangler secret put SUPABASE_KEY   # the publishable key, not the secret one
   npm run deploy
   ```

   After this first time, a merge into `main` that changes `worker/` puts the site live by itself. Pull requests get no public preview, because an old version would stay reachable on its link.

To run it on your own machine, copy `.env.example` to `.env` for ingestion and `worker/.dev.vars.example` to `worker/.dev.vars` for the site:

```bash
pip install -r requirements.txt
python -m app.ingest
cd worker && npm run dev   # uses your Cloudflare account for the models
```

Options for ingestion, also offered by the workflow:

- `--topics "quantum computing"` adds documents on other topics once. To follow a topic for good, add it to `TOPICS` in `app/sources.py`.
- `--days 120` reads everything from that many days again. Use it after changing how documents are split.

Python packages are pinned with their hashes. To change or update them, edit `requirements.in`, then run:

```bash
uv pip compile --universal --python-version 3.12 --generate-hashes --upgrade requirements.in -o requirements.txt
uv pip compile --universal --python-version 3.12 --generate-hashes --upgrade requirements-dev.in -o requirements-dev.txt
```

## Limits

Each visitor can ask five questions a minute and 15 a day, and the site answers 80 questions a day in total. The numbers are in `worker/wrangler.jsonc` and `daily` in `worker/src/index.ts`. A day starts at midnight UTC, when the free allowance of Workers AI does. The database counts the questions under a keyed hash of the visitor's address that changes every day, and does not store the address.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
cd worker && npm ci && npm run check && npm test
```

Both run offline. The Python tests use real records from the register. The Worker tests apply `db/schema.sql` to an in-memory Postgres and search it. Set `TEST_DATABASE_URL` to an empty Postgres with pgvector to test the Python storage code against a real one, as CI does.

## Limits

- Answers are written by a language model from at most eight passages. They can miss nuance, and a request for "all" or "the newest" rules covers only the passages found.
- A detail deep in a long document is not in the index unless its passage mentions a topic.
- The filters and the card use the register's record. A deadline that only the document mentions is on the card as "more dates in the document".
- A comment deadline is the one printed in that document. When an agency extends it, the register publishes a separate document and leaves the first one unchanged.
- Notices, presidential documents and anything older than 120 days are not covered.

## License

MIT for the code. Federal Register content is a US government work.
