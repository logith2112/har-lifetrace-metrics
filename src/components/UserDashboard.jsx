import { useState, useEffect } from 'react';
import { 
  User, 
  LogOut, 
  Database, 
  ShieldCheck, 
  RefreshCw, 
  Trash2, 
  UploadCloud, 
  AlertTriangle, 
  Activity, 
  CheckCircle2, 
  Layers,
  Lock,
  Plus
} from 'lucide-react';
import { 
  fetchUserActivityRecords, 
  deleteUserActivityRecord, 
  importLocalRecordsToAccount, 
  insertUserActivityRecord 
} from '../lib/supabaseClient';

export default function UserDashboard({ 
  user, 
  onSignOut, 
  localLogs = [], 
  onNotification 
}) {
  const [cloudRecords, setCloudRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [importing, setImporting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [actionSuccess, setActionSuccess] = useState('');

  useEffect(() => {
    let isMounted = true;
    async function loadInitialRecords() {
      try {
        const data = await fetchUserActivityRecords();
        if (isMounted) {
          setCloudRecords(data);
          setLoading(false);
        }
      } catch (err) {
        if (isMounted) {
          setErrorMsg(err.message || 'Failed to fetch personal records from Supabase.');
          setLoading(false);
        }
      }
    }

    loadInitialRecords();
    return () => {
      isMounted = false;
    };
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    setErrorMsg('');
    try {
      const data = await fetchUserActivityRecords();
      setCloudRecords(data);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to refresh records.');
    } finally {
      setRefreshing(false);
    }
  };

  const handleDeleteRecord = async (recordId) => {
    try {
      await deleteUserActivityRecord(recordId);
      setCloudRecords(prev => prev.filter(r => r.id !== recordId));
      setActionSuccess('Record removed from your personal cloud history.');
      setTimeout(() => setActionSuccess(''), 3000);
      onNotification?.('info', 'Cloud record deleted.');
    } catch (err) {
      setErrorMsg(err.message || 'Failed to delete record.');
    }
  };

  const handleImportLocalRecords = async () => {
    if (!localLogs || localLogs.length === 0) {
      setErrorMsg('No browser-local records found to import.');
      return;
    }

    setImporting(true);
    setErrorMsg('');
    try {
      const imported = await importLocalRecordsToAccount(localLogs);
      setActionSuccess(`Successfully imported ${imported.length} local records into your cloud account.`);
      setTimeout(() => setActionSuccess(''), 4000);
      onNotification?.('info', `Imported ${imported.length} records to Supabase.`);
      handleRefresh();
    } catch (err) {
      setErrorMsg(err.message || 'Failed to import local records.');
    } finally {
      setImporting(false);
    }
  };

  const handleCreateTestRecord = async (activityName = 'Walking') => {
    try {
      const newRec = await insertUserActivityRecord({
        activity: activityName,
        confidence: 97.4,
        source: 'Camera',
        metadata: { clientTimestamp: new Date().toISOString(), testEntry: true },
      });
      setCloudRecords(prev => [newRec, ...prev]);
      setActionSuccess(`Inserted test record (${activityName}) under your User ID.`);
      setTimeout(() => setActionSuccess(''), 3000);
      onNotification?.('info', `Cloud record added: ${activityName}`);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to insert test record.');
    }
  };

  return (
    <div className="space-y-8">
      
      {/* 1. Account Header Banner */}
      <div className="p-6 sm:p-8 rounded-3xl border border-white/10 bg-gradient-to-r from-[#0d0929] via-[#120836] to-[#0d0929] backdrop-blur-xl relative overflow-hidden shadow-2xl">
        <div className="absolute top-0 right-0 w-80 h-80 bg-cyan-500/5 rounded-full blur-3xl pointer-events-none" />
        
        <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-6 relative z-10">
          
          <div className="flex items-center space-x-4">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-tr from-cyan-500/20 to-purple-600/30 border border-cyan-500/40 flex items-center justify-center text-cyan-300 shadow-[0_0_20px_rgba(6,182,212,0.2)]">
              <User className="w-7 h-7" />
            </div>
            <div className="space-y-1">
              <div className="flex items-center space-x-2">
                <span className="text-[10px] font-bold text-cyan-400 uppercase tracking-widest font-mono">
                  Personal Account Session
                </span>
                <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
                  <ShieldCheck className="w-3 h-3 mr-1" />
                  RLS Protected
                </span>
              </div>
              <h1 className="text-xl sm:text-2xl font-bold font-outfit text-white">
                {user.email}
              </h1>
              <div className="flex items-center space-x-2 text-xs text-slate-400 font-mono">
                <span className="text-slate-500">UID:</span>
                <span className="truncate max-w-[220px] sm:max-w-none text-slate-300">{user.id}</span>
              </div>
            </div>
          </div>

          <div className="flex items-center space-x-3 w-full md:w-auto justify-end">
            <button
              onClick={handleRefresh}
              disabled={refreshing}
              className="px-3.5 py-2.5 rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 text-slate-300 hover:text-white text-xs font-semibold flex items-center space-x-1.5 transition-all cursor-pointer"
              title="Refresh cloud activity records"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin text-cyan-400' : ''}`} />
              <span>Refresh</span>
            </button>

            <button
              onClick={onSignOut}
              className="px-4 py-2.5 rounded-xl border border-red-500/30 bg-red-950/20 hover:bg-red-900/30 text-red-300 hover:text-red-200 text-xs font-semibold flex items-center space-x-2 transition-all cursor-pointer shadow-lg shadow-red-950/20"
            >
              <LogOut className="w-4 h-4" />
              <span>Sign Out</span>
            </button>
          </div>

        </div>

        {/* Security & Architecture Badges */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-6 pt-6 border-t border-white/5 text-xs text-slate-400">
          <div className="flex items-center space-x-2">
            <Lock className="w-4 h-4 text-cyan-400 shrink-0" />
            <span>Row Level Security (RLS) restricts database queries strictly to your <code className="text-cyan-300">auth.uid()</code>.</span>
          </div>
          <div className="flex items-center space-x-2">
            <Activity className="w-4 h-4 text-purple-400 shrink-0" />
            <span>MoveNet camera inference runs 100% locally in browser memory.</span>
          </div>
          <div className="flex items-center space-x-2">
            <Database className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>Records isolated in PostgreSQL with foreign-key cascade deletion.</span>
          </div>
        </div>

      </div>

      {/* Messages */}
      {errorMsg && (
        <div className="p-4 rounded-2xl bg-red-950/30 border border-red-500/30 text-red-300 text-xs flex items-center space-x-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-red-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {actionSuccess && (
        <div className="p-4 rounded-2xl bg-emerald-950/30 border border-emerald-500/30 text-emerald-300 text-xs flex items-center space-x-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
          <span>{actionSuccess}</span>
        </div>
      )}

      {/* 2. Personal Cloud Records vs Browser Local History */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Cloud Records Section */}
        <div className="lg:col-span-8 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/50 backdrop-blur-xl space-y-6">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 pb-4 border-b border-white/5">
            <div>
              <div className="flex items-center space-x-2">
                <Database className="w-4 h-4 text-cyan-400" />
                <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">
                  Personal Activity Records
                </h3>
                <span className="px-2 py-0.5 rounded-full text-[10px] bg-cyan-500/10 text-cyan-400 font-mono font-bold border border-cyan-500/20">
                  {cloudRecords.length}
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                Stored in Supabase database and filtered by PostgreSQL RLS policy.
              </p>
            </div>

            <div className="flex items-center space-x-2">
              <button
                onClick={() => handleCreateTestRecord('Walking')}
                className="px-3 py-1.5 rounded-lg border border-cyan-500/30 bg-cyan-950/30 hover:bg-cyan-900/40 text-cyan-300 text-xs font-semibold flex items-center space-x-1 cursor-pointer transition-all"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Log Test Record</span>
              </button>
            </div>
          </div>

          {loading ? (
            <div className="py-12 text-center text-slate-400 text-xs">
              <RefreshCw className="w-5 h-5 animate-spin mx-auto text-cyan-400 mb-2" />
              <span>Querying isolated cloud records...</span>
            </div>
          ) : cloudRecords.length === 0 ? (
            <div className="py-12 text-center text-slate-400 text-xs space-y-3">
              <Activity className="w-8 h-8 mx-auto text-slate-600" />
              <p className="max-w-md mx-auto text-slate-400">
                You have no activity records stored in your cloud account yet. Perform live camera detection in the <strong>Live Detect</strong> tab, or click &quot;Log Test Record&quot; to test your RLS-isolated personal database.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400 font-mono text-[11px]">
                    <th className="pb-3 font-semibold">Activity</th>
                    <th className="pb-3 font-semibold">Confidence</th>
                    <th className="pb-3 font-semibold">Source</th>
                    <th className="pb-3 font-semibold">Timestamp</th>
                    <th className="pb-3 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {cloudRecords.map((record) => (
                    <tr key={record.id} className="hover:bg-white/[0.02] transition-colors">
                      <td className="py-3 font-bold text-white flex items-center space-x-2">
                        <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                        <span>{record.activity}</span>
                      </td>
                      <td className="py-3 font-mono text-cyan-300">
                        {record.confidence ? `${Number(record.confidence).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-3">
                        <span className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold border ${
                          record.source === 'Camera'
                            ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                            : record.source === 'Demo'
                            ? 'bg-purple-500/10 text-purple-400 border-purple-500/30'
                            : 'bg-amber-500/10 text-amber-400 border-amber-500/30'
                        }`}>
                          {record.source || 'Camera'}
                        </span>
                      </td>
                      <td className="py-3 text-slate-400 font-mono text-[11px]">
                        {record.timestamp ? new Date(record.timestamp).toLocaleString() : '—'}
                      </td>
                      <td className="py-3 text-right">
                        <button
                          onClick={() => handleDeleteRecord(record.id)}
                          className="p-1.5 rounded-lg text-slate-500 hover:text-red-400 hover:bg-red-950/20 transition-all cursor-pointer"
                          title="Delete record"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Local History & Migration Card */}
        <div className="lg:col-span-4 space-y-6">
          <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/50 backdrop-blur-xl space-y-5">
            <div className="flex items-center space-x-2">
              <Layers className="w-4 h-4 text-purple-400" />
              <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">
                Local History Migration
              </h3>
            </div>
            
            <p className="text-xs text-slate-300 leading-relaxed">
              Browser-local records ({localLogs.length} found) are stored in your device&apos;s localStorage and are preserved as unverified local history. They are <strong>never automatically uploaded</strong> to your account without explicit confirmation.
            </p>

            <div className="p-3.5 rounded-xl border border-white/5 bg-black/30 space-y-2">
              <div className="flex justify-between text-xs">
                <span className="text-slate-400">Local Unverified Records:</span>
                <span className="font-mono font-bold text-white">{localLogs.length}</span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-slate-400">Account Cloud Records:</span>
                <span className="font-mono font-bold text-cyan-300">{cloudRecords.length}</span>
              </div>
            </div>

            <button
              onClick={handleImportLocalRecords}
              disabled={importing || localLogs.length === 0}
              className="w-full py-3 rounded-xl bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white font-bold text-xs shadow-lg shadow-purple-600/20 cursor-pointer transition-all flex items-center justify-center space-x-2 disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <UploadCloud className="w-4 h-4" />
              <span>{importing ? 'Importing Records...' : 'Import Local Records to Account'}</span>
            </button>
            <p className="text-[10px] text-slate-500 text-center">
              Imported items will be tagged with your User ID and marked as source &quot;Imported&quot; or &quot;Camera&quot;.
            </p>
          </div>

          {/* Privacy Notice Box */}
          <div className="p-5 rounded-2xl border border-cyan-500/20 bg-cyan-950/10 space-y-2.5">
            <div className="flex items-center space-x-2 text-cyan-300 font-bold text-xs">
              <ShieldCheck className="w-4 h-4 text-cyan-400 shrink-0" />
              <span>Camera Privacy Guarantee</span>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">
              Your webcam video feed is processed completely inside your browser using TensorFlow.js WebGL shaders. No video pixels, video streams, or raw skeleton tensors are ever transmitted to Supabase or any remote server.
            </p>
          </div>

        </div>

      </div>

    </div>
  );
}
