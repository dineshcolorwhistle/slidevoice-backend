-- ============================================================================
-- SlideVoice Supabase Schema (Postgres + RLS + Storage Buckets)
-- Run this in your Supabase project's SQL Editor before enabling
-- STORAGE_BACKEND=supabase and AUTH_REQUIRED=true.
-- ============================================================================

create extension if not exists pgcrypto;

-- 1. User Profiles & Monthly Credit Quotas
create table if not exists public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  email text not null default '',
  plan text not null default 'free' check (plan in ('free', 'pro', 'enterprise')),
  monthly_credits_used integer not null default 0 check (monthly_credits_used >= 0),
  monthly_credits_limit integer not null default 500 check (monthly_credits_limit >= 0),
  reset_at timestamptz not null default (date_trunc('month', now()) + interval '1 month'),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.profiles enable row level security;

drop policy if exists "Users can read own profile" on public.profiles;
create policy "Users can read own profile"
  on public.profiles for select
  using (auth.uid() = id);

-- Auto-create profile row whenever a new user signs up via Supabase Auth
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.profiles (id, email)
  values (new.id, coalesce(new.email, ''))
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute procedure public.handle_new_user();

-- Atomic credit check + increment RPC used by the backend service_role client
create or replace function public.consume_user_credits(
  p_user_id uuid,
  p_email text default '',
  p_cost integer default 1,
  p_default_limit integer default 500
)
returns table (
  allowed boolean,
  credits_used integer,
  credits_limit integer,
  plan text
)
language plpgsql
security definer
set search_path = public
as $$
declare
  v_row public.profiles%rowtype;
begin
  insert into public.profiles (id, email, monthly_credits_limit)
  values (p_user_id, coalesce(p_email, ''), p_default_limit)
  on conflict (id) do nothing;

  select * into v_row
  from public.profiles
  where id = p_user_id
  for update;

  if now() >= v_row.reset_at then
    update public.profiles
    set
      monthly_credits_used = 0,
      reset_at = date_trunc('month', now()) + interval '1 month',
      updated_at = now()
    where id = p_user_id
    returning * into v_row;
  end if;

  if p_cost <= 0 then
    return query select true, v_row.monthly_credits_used, v_row.monthly_credits_limit, v_row.plan;
    return;
  end if;

  if v_row.monthly_credits_used + p_cost > v_row.monthly_credits_limit then
    return query select false, v_row.monthly_credits_used, v_row.monthly_credits_limit, v_row.plan;
    return;
  end if;

  update public.profiles
  set
    monthly_credits_used = v_row.monthly_credits_used + p_cost,
    updated_at = now()
  where id = p_user_id
  returning * into v_row;

  return query select true, v_row.monthly_credits_used, v_row.monthly_credits_limit, v_row.plan;
end;
$$;

-- 2. Custom Cloned Voice Profiles ("Train My Voice" + Consent Audit)
create table if not exists public.voice_profiles (
  id text primary key,
  user_id uuid not null references auth.users (id) on delete cascade,
  name text not null,
  provider text not null,
  remote_voice_id text,
  storage_path text not null,
  duration_sec double precision,
  consent_confirmed boolean not null default false,
  consent_text text not null,
  consent_at timestamptz not null default now(),
  created_at timestamptz not null default now()
);

create index if not exists idx_voice_profiles_user_id
  on public.voice_profiles (user_id, created_at desc);

alter table public.voice_profiles enable row level security;

drop policy if exists "Users manage own voice profiles" on public.voice_profiles;
create policy "Users manage own voice profiles"
  on public.voice_profiles for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- 3. SHA-256 Narration Script & Audio Cache
create table if not exists public.narration_cache (
  cache_key text primary key,
  kind text not null check (kind in ('script', 'audio')),
  script_text text,
  storage_path text,
  mime_type text,
  provider text,
  hit_count integer not null default 0,
  created_at timestamptz not null default now(),
  last_accessed_at timestamptz not null default now()
);

alter table public.narration_cache enable row level security;
-- No public RLS policy: accessed strictly via backend service_role key.

-- 4. API Usage Audit Logs
create table if not exists public.usage_logs (
  id bigint generated always as identity primary key,
  user_id uuid references auth.users (id) on delete set null,
  action text not null,
  provider text,
  units integer not null default 0,
  cached boolean not null default false,
  created_at timestamptz not null default now()
);

create index if not exists idx_usage_logs_user_created
  on public.usage_logs (user_id, created_at desc);

alter table public.usage_logs enable row level security;

drop policy if exists "Users can read own usage logs" on public.usage_logs;
create policy "Users can read own usage logs"
  on public.usage_logs for select
  using (auth.uid() = user_id);

-- 5. Private Storage Buckets for Voice Samples & Cached Audio
insert into storage.buckets (id, name, public)
values ('voice-samples', 'voice-samples', false)
on conflict (id) do nothing;

insert into storage.buckets (id, name, public)
values ('audio-cache', 'audio-cache', false)
on conflict (id) do nothing;
