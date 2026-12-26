# Full-Stack Web & Backend Technical Reference
## FastAPI Async Patterns
- **Event Loop Discipline**: Use `async def` only with non-blocking I/O (`httpx.AsyncClient`, `asyncpg`); offload blocking sync/CPU work via `asyncio.to_thread()` or plain `def` routes (AnyIO threadpool).
- **Async SQLAlchemy 2.0**: Configure `create_async_engine("postgresql+asyncpg://...")` and `async_sessionmaker(expire_on_commit=False)`; yield sessions via `Depends` with `async with` and eager-load relations (`selectinload`/`joinedload`).
- **Lifespan & Concurrency**: Init/close shared pools and HTTP clients in `@asynccontextmanager` `lifespan` (not `on_event`); fan out parallel I/O with `asyncio.gather()` and defer post-response work via `BackgroundTasks`.
- **Validation & Safety**: Use Pydantic v2 (`BaseSettings`, `model_validate`), return typed response models, and never swallow `asyncio.CancelledError` in broad `except` blocks.
## Next.js App Router
- **Server-First Boundary**: Components in `app/` are React Server Components (fetch DB/API secrets directly); push `'use client'` to interactive leaves only and pass strictly JSON-serializable props.
- **Streaming & Errors**: Wrap slow async RSCs in `<Suspense>` or `loading.tsx`; isolate failures with `'use client'` `error.tsx` and trigger `notFound()` -> `not-found.tsx`.
- **Caching & Mutations**: Next 15+ leaves `fetch` and `GET` Route Handlers uncached by default (opt in with `cache: 'force-cache'` or `next: { revalidate }`); mutate via Server Actions (`'use server'` + `revalidatePath`/`revalidateTag`).
- **API & Dynamic Opt-In**: Use `app/api/**/route.ts` for webhooks/external REST; reading `cookies()`, `headers()`, or `searchParams` opts the route into dynamic per-request rendering.
## TypeScript
- **Strict Compiler Flags**: Enable `"strict": true` and `"noUncheckedIndexedAccess": true` (index lookups yield `T | undefined`); prefer `unknown` + narrowing over `any`.
- **Type Patterns**: Use `satisfies` + `as const` to validate config shapes without widening literals; model state/API results as discriminated unions for exhaustive `switch` checks.
- **End-to-End Contracts**: Derive runtime validation and static types from one source (`z.infer<typeof Schema>`) and sync generated OpenAPI/Supabase DB types.
## Tailwind CSS
- **Design Tokens & Overrides**: Define `@theme` CSS variables (v4) or theme extensions (v3); merge conditional classes safely with `cn()` (`clsx` + `tailwind-merge`) and never interpolate dynamic class strings (`bg-${c}-500` fails purge).
- **Layout & Responsive**: Build mobile-first (`sm:`/`md:`/`lg:`), use Flex/Grid with `gap-*` and `min-w-0` on flex/grid children to prevent text overflow, plus `size-*` and `sr-only` for accessible controls.
## PostgreSQL & Supabase (RLS & Indexing)
- **RLS Fundamentals**: `ALTER TABLE t ENABLE ROW LEVEL SECURITY` denies all by default; scope policies `TO authenticated`/`anon` and enforce both `USING` (reads/targets) and `WITH CHECK` (inserts/updates).
- **RLS Performance**: Wrap auth calls as scalar subqueries—`USING ((select auth.uid()) = user_id)`—so Postgres caches once per statement (InitPlan) vs. per row; index every RLS filter and foreign-key column.
- **Security Definer Helpers**: Put multi-table/role lookups in `SECURITY DEFINER` functions inside a private schema with `SET search_path = ''`, explicit `auth.uid()` checks, and `REVOKE EXECUTE` from public roles.
- **Indexing Rules**: Composite B-tree columns go equality-first, range/sort-last (`(tenant_id, created_at DESC)`); use partial indexes (`WHERE deleted_at IS NULL`), `INCLUDE` covering indexes, and GIN (`jsonb_path_ops`, `tsvector`).
- **Connection Pooling**: Point serverless/FastAPI at Supavisor transaction pooler (port `6543`) and set `connect_args={"statement_cache_size": 0}` in `asyncpg` to avoid prepared-statement collisions.
## Free-Tier Deployment (Vercel & Render)
- **Vercel (Next.js)**: Hobby tier is free for non-commercial use with Git preview deploys and Fluid Compute (~10–60s execution); keep secrets out of `NEXT_PUBLIC_*` env vars.
- **Render (FastAPI)**: Free Web Service (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`) sleeps after 15m idle (~30–60s cold start, 750 free hrs/mo); expose `/healthz` and keep all state external.
- **Database & CORS Pairing**: Render free Postgres expires after 30 days—pair Vercel + Render with Supabase free tier (500MB, pauses after 7d inactivity) and restrict FastAPI `CORSMiddleware` `allow_origins` to the Vercel URL.
