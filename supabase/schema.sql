-- ==============================================================================
-- Human Activity Recognition (HAR) System - Supabase Database Schema
-- Row Level Security (RLS) Configuration for Secure Multi-User Activity Isolation
-- ==============================================================================

-- 1. Create the activity_records table
CREATE TABLE IF NOT EXISTS public.activity_records (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE DEFAULT auth.uid(),
    activity TEXT NOT NULL,
    confidence NUMERIC(5, 2) NOT NULL DEFAULT 0.00,
    source TEXT NOT NULL DEFAULT 'Camera' CHECK (source IN ('Camera', 'Demo', 'Unverified/Legacy', 'Imported')),
    metadata JSONB DEFAULT '{}'::jsonb,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now()),
    created_at TIMESTAMPTZ NOT NULL DEFAULT timezone('utc'::text, now())
);

-- 2. Performance indexes
CREATE INDEX IF NOT EXISTS idx_activity_records_user_id 
    ON public.activity_records(user_id);

CREATE INDEX IF NOT EXISTS idx_activity_records_user_timestamp 
    ON public.activity_records(user_id, timestamp DESC);

-- 3. ENABLE ROW LEVEL SECURITY (RLS)
-- This is mandatory. Without RLS, all authenticated users could read all records.
ALTER TABLE public.activity_records ENABLE ROW LEVEL SECURITY;

-- 4. ROW LEVEL SECURITY POLICIES
-- Policy 1: SELECT (Users can ONLY view their own records)
DROP POLICY IF EXISTS "Users can only select their own activity records" ON public.activity_records;
CREATE POLICY "Users can only select their own activity records"
    ON public.activity_records
    FOR SELECT
    TO authenticated
    USING (auth.uid() = user_id);

-- Policy 2: INSERT (Users can ONLY insert records assigned to their own user_id)
DROP POLICY IF EXISTS "Users can only insert their own activity records" ON public.activity_records;
CREATE POLICY "Users can only insert their own activity records"
    ON public.activity_records
    FOR INSERT
    TO authenticated
    WITH CHECK (auth.uid() = user_id);

-- Policy 3: UPDATE (Users can ONLY update their own records)
DROP POLICY IF EXISTS "Users can only update their own activity records" ON public.activity_records;
CREATE POLICY "Users can only update their own activity records"
    ON public.activity_records
    FOR UPDATE
    TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

-- Policy 4: DELETE (Users can ONLY delete their own records)
DROP POLICY IF EXISTS "Users can only delete their own activity records" ON public.activity_records;
CREATE POLICY "Users can only delete their own activity records"
    ON public.activity_records
    FOR DELETE
    TO authenticated
    USING (auth.uid() = user_id);

-- 5. Disallow public (unauthenticated) access completely
-- Public / anonymous users have ZERO access to activity_records via PostgREST.
REVOKE ALL ON public.activity_records FROM anon;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.activity_records TO authenticated;
