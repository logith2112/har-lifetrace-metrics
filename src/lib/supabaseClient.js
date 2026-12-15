import { createClient } from '@supabase/supabase-js';

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
const supabaseAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

export const isSupabaseConfigured = () => {
  if (!supabaseUrl || !supabaseAnonKey) return false;
  if (supabaseUrl.trim() === '' || supabaseAnonKey.trim() === '') return false;
  if (supabaseUrl.includes('your-project-id')) return false;
  if (supabaseAnonKey.includes('your-anon-public-key')) return false;
  // Must be a valid Supabase URL
  if (!supabaseUrl.includes('.supabase.co')) return false;
  // Key must be either old eyJ... JWT format or new sb_publishable_... format
  const isJwtKey = supabaseAnonKey.startsWith('eyJ');
  const isPublishableKey = supabaseAnonKey.startsWith('sb_publishable_');
  if (!isJwtKey && !isPublishableKey) return false;
  return true;
};

export const supabase = isSupabaseConfigured()
  ? createClient(supabaseUrl, supabaseAnonKey, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
      },
    })
  : null;

/**
 * Fetch authenticated user's activity records from Supabase.
 * Enforced by Row Level Security (RLS) in postgres: auth.uid() = user_id.
 */
export async function fetchUserActivityRecords() {
  if (!supabase) {
    throw new Error('Supabase client is not configured.');
  }

  const { data, error } = await supabase
    .from('activity_records')
    .select('id, user_id, activity, confidence, source, timestamp, metadata')
    .order('timestamp', { ascending: false })
    .limit(50);

  if (error) {
    throw error;
  }
  return data || [];
}

/**
 * Insert a new activity record for the authenticated user.
 */
export async function insertUserActivityRecord({ activity, confidence, source = 'Camera', metadata = {} }) {
  if (!supabase) {
    throw new Error('Supabase client is not configured.');
  }

  const { data: { user } } = await supabase.auth.getUser();
  if (!user) {
    throw new Error('User is not authenticated.');
  }

  const newRecord = {
    user_id: user.id,
    activity,
    confidence: Number(confidence) || 0,
    source,
    metadata,
    timestamp: new Date().toISOString(),
  };

  const { data, error } = await supabase
    .from('activity_records')
    .insert([newRecord])
    .select()
    .single();

  if (error) {
    throw error;
  }
  return data;
}

/**
 * Import browser-local unverified logs into the authenticated user's account upon explicit request.
 */
export async function importLocalRecordsToAccount(localLogs) {
  if (!supabase) {
    throw new Error('Supabase client is not configured.');
  }

  const { data: { user } } = await supabase.auth.getUser();
  if (!user) {
    throw new Error('User is not authenticated.');
  }

  if (!localLogs || localLogs.length === 0) {
    return [];
  }

  const records = localLogs.map((log) => ({
    user_id: user.id,
    activity: log.activity || 'Unknown',
    confidence: Number(log.confidence) || 0,
    source: log.source === 'Camera' ? 'Camera' : (log.source === 'Demo' ? 'Demo' : 'Imported'),
    metadata: {
      originalId: log.id,
      importedAt: new Date().toISOString(),
    },
    timestamp: log.timestamp ? new Date(log.timestamp).toISOString() : new Date().toISOString(),
  }));

  const { data, error } = await supabase
    .from('activity_records')
    .insert(records)
    .select();

  if (error) {
    throw error;
  }
  return data || [];
}

/**
 * Delete a specific record owned by the authenticated user.
 */
export async function deleteUserActivityRecord(recordId) {
  if (!supabase) {
    throw new Error('Supabase client is not configured.');
  }

  const { error } = await supabase
    .from('activity_records')
    .delete()
    .eq('id', recordId);

  if (error) {
    throw error;
  }
}
