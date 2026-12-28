-- RegRadar database objects. Safe to run more than once.
-- Tables sit in schema "rag", which the Supabase REST API does not expose. The Worker reads through the
-- functions at the bottom with a publishable key; it cannot write, or read the tables directly.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create schema if not exists rag;

do $$ begin create role rag_ingest nologin; exception when duplicate_object then null; end $$;
grant usage on schema rag, extensions to rag_ingest;

create table if not exists rag.federal_register_chunks (
  id text primary key,
  doc_id text not null,
  content text not null,
  metadata jsonb not null default '{}'::jsonb,
  content_hash text not null,
  -- Half precision: 2 bytes a dimension. No HNSW index: at this size an exact search is fast, never
  -- misses rows when filters are used, and needs no index memory.
  embedding extensions.halfvec(1024) not null,
  updated_at timestamptz not null default now(),
  words tsvector generated always as (to_tsvector('english'::regconfig, content)) stored
);
create index if not exists federal_register_chunks_doc_idx on rag.federal_register_chunks (doc_id);
create index if not exists federal_register_chunks_meta_idx on rag.federal_register_chunks using gin (metadata jsonb_path_ops);
create index if not exists federal_register_chunks_words_idx on rag.federal_register_chunks using gin (words);

alter table rag.federal_register_chunks enable row level security;
drop policy if exists ingest_all on rag.federal_register_chunks;
create policy ingest_all on rag.federal_register_chunks to rag_ingest using (true) with check (true);
grant select, insert, update, delete on rag.federal_register_chunks to rag_ingest;

-- Searches by meaning and by words, and fuses the two rankings (reciprocal rank fusion, k = 60).
-- "score" is the cosine similarity; the order of the rows is the fused ranking.
-- With "newest" it returns one passage each of the twelve most relevant documents, newest first. With
-- "closing_from" it does the same for documents open for comments on that day, nearest deadline first.
-- Without a subject both list every document, and their score is 1: there is nothing to be similar to.
drop function if exists public.federal_register_chunks_search(text, text, int, jsonb);
drop function if exists public.federal_register_chunks_search(text, text, int, jsonb, boolean);
create or replace function public.federal_register_chunks_search(
  query_embedding text, query_text text, match_count int default 8, filter jsonb default '{}'::jsonb, newest boolean default false,
  closing_from date default null)
returns table (id text, content text, metadata jsonb, score double precision)
language sql stable security definer set search_path = rag, extensions, pg_temp as $$
  with question as materialized (
    -- Read once here: written into the query below, the vector would be parsed again for every passage.
    select query_embedding::halfvec(1024) as embedding,
      -- A document has a list of agencies, and the filter matches any of them.
      (filter - 'agency') || case when filter ? 'agency'
        then jsonb_build_object('agencies', jsonb_build_array(filter -> 'agency')) else '{}'::jsonb end as metadata,
      case when newest or closing_from is not null then 1 else 3 end as per_document,
      -- Without a subject ("the latest rules"), relevance has nothing to go by and only the date counts.
      (newest or closing_from is not null) and to_tsvector('english', query_text) = ''::tsvector as any_subject
  ),
  passages as materialized (
    select c.id, c.doc_id, c.embedding <=> (select q.embedding from question q) as distance
    from federal_register_chunks c where c.metadata @> (select q.metadata from question q)
      and (closing_from is null or c.metadata ->> 'comments_close_on' >= closing_from::text)
  ),
  -- Both rankings take a few passages of a document at most, so that one long rule cannot fill them.
  by_meaning as (
    select p.id, row_number() over (order by p.distance, p.id) as place
    from (select *, row_number() over (partition by doc_id order by distance, passages.id) as nth from passages) p
    where p.nth <= (select q.per_document from question q) order by p.distance, p.id
    limit (select case when q.any_subject then null else 24 end from question q)
  ),
  found as materialized (
    select t.lexeme, c.id
    from (select lexeme, quote_literal(lexeme)::tsquery as word from unnest(to_tsvector('english', query_text)) limit 40) t
    join federal_register_chunks c on c.words @@ t.word
  ),
  -- Any word of the question may match, except those that a quarter of the index contains ("rule", "propose").
  terms as materialized (
    select f.lexeme from found f group by f.lexeme
    having count(*) <= greatest(24, (select count(*) from federal_register_chunks) / 4)
  ),
  matches as materialized (
    select p.id, p.doc_id, p.distance, m.terms,
      ts_rank_cd(c.words, (select string_agg(quote_literal(t.lexeme), ' | ')::tsquery from terms t)) as density
    from (select f.id, count(*) as terms from found f join terms using (lexeme) group by f.id) m
    join federal_register_chunks c on c.id = m.id join passages p on p.id = m.id
  ),
  -- ts_rank_cd counts repeats, so on its own a passage that repeats one word beats one that has them all.
  by_words as (
    select m.id, row_number() over (order by m.terms desc, m.density desc, m.distance, m.id) as place
    from (select *, row_number() over (partition by doc_id order by terms desc, density desc, distance, matches.id) as nth from matches) m
    where m.nth <= (select q.per_document from question q) order by m.terms desc, m.density desc, m.distance, m.id limit 24
  ),
  fused as (
    select p.id, p.doc_id, p.distance, coalesce(1.0 / (60 + v.place), 0) + coalesce(1.0 / (60 + w.place), 0) as worth
    from by_meaning v full join by_words w on w.id = v.id join passages p on p.id = coalesce(v.id, w.id)
  ),
  best as (
    select f.*, row_number() over (partition by f.doc_id order by f.worth desc, f.distance) as nth from fused f
  ),
  ranked as (
    select b.*, row_number() over (order by b.worth desc, b.distance, b.id) as place
    from best b where b.nth <= (select q.per_document from question q)
  )
  select c.id, c.content, c.metadata, case when (select q.any_subject from question q) then 1 else 1 - r.distance end as score
  from ranked r join federal_register_chunks c on c.id = r.id
  where not (newest or closing_from is not null) or r.place <= 12 or (select q.any_subject from question q)
  order by case when closing_from is not null then c.metadata ->> 'comments_close_on' end nulls last,
    case when newest then c.metadata ->> 'published' end desc nulls last, r.place
  limit least(greatest(match_count, 1), 50)
$$;

create or replace function public.federal_register_chunks_facets()
returns jsonb language sql stable security definer set search_path = rag, pg_temp as $$
  -- All chunks of a document share these values, so one chunk of each is enough.
  with documents as materialized (
    select distinct on (doc_id) metadata from federal_register_chunks order by doc_id
  )
  select jsonb_build_object(
    'agency', (select coalesce(jsonb_agg(distinct a), '[]') from documents, jsonb_array_elements_text(metadata -> 'agencies') a),
    'type', (select coalesce(jsonb_agg(distinct metadata ->> 'type'), '[]') from documents),
    'year', (select coalesce(jsonb_agg(y order by y desc), '[]') from (select distinct metadata ->> 'year' as y from documents) years))
$$;

create or replace function public.federal_register_chunks_stats()
returns jsonb language sql stable security definer set search_path = rag, pg_temp as $$
  select jsonb_build_object('chunks', count(*), 'documents', count(distinct doc_id), 'updated_at', max(updated_at))
  from federal_register_chunks
$$;

do $$ declare f text; begin
  foreach f in array array['federal_register_chunks_search(text, text, int, jsonb, boolean, date)', 'federal_register_chunks_facets()',
                           'federal_register_chunks_stats()'] loop
    execute format('revoke all on function public.%s from public', f);
    execute format('grant execute on function public.%s to anon, authenticated, service_role', f);
  end loop;
end $$;

-- How many questions were asked today. This part is identical in all five RAG repos, which can share a database.
-- The Worker counts a question before it is answered. A day runs from midnight to midnight UTC, like the free
-- allowance of Workers AI. `visitor` is a keyed hash that changes every day, never an address; '' is the whole site.
create table if not exists rag.questions_asked (
  site text not null,
  day date not null,
  visitor text not null,
  asked int not null,
  primary key (site, day, visitor)
);
alter table rag.questions_asked enable row level security;

-- Counts one question and returns 'ok', or returns which limit is used up: 'visitor' or 'site'.
create or replace function public.rag_count_question(site text, visitor text, visitor_limit int, site_limit int)
returns text language plpgsql security definer set search_path = rag, pg_temp as $$
#variable_conflict use_column
declare
  today constant date := (now() at time zone 'utc')::date;
  total int;
begin
  if coalesce($1, '') = '' or coalesce($2, '') = '' then raise exception 'site and visitor are required'; end if;
  -- One statement each, so that questions sent at the same moment cannot slip past a limit together.
  insert into questions_asked as q values ($1, today, $2, 1)
    on conflict (site, day, visitor) do update set asked = q.asked + 1 where q.asked < $3;
  if not found then return 'visitor'; end if;
  insert into questions_asked as q values ($1, today, '', 1)
    on conflict (site, day, visitor) do update set asked = q.asked + 1 where q.asked < $4
    returning q.asked into total;
  if not found then return 'site'; end if;
  if total = 1 then delete from questions_asked q where q.site = $1 and q.day < today; end if;
  return 'ok';
end $$;
revoke all on function public.rag_count_question(text, text, int, int) from public;
grant execute on function public.rag_count_question(text, text, int, int) to anon, authenticated, service_role;
