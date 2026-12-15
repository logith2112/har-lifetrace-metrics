import { useState } from 'react';
import { 
  Lock, 
  Mail, 
  KeyRound, 
  ArrowRight, 
  AlertCircle, 
  CheckCircle2, 
  X, 
  Loader2, 
  Eye, 
  EyeOff, 
  ShieldCheck, 
  FileCode2 
} from 'lucide-react';
import { supabase, isSupabaseConfigured } from '../lib/supabaseClient';

export default function AuthModal({ isOpen, onClose, onAuthSuccess, initialMode = 'signin' }) {
  const [mode, setMode] = useState(initialMode); // 'signin' | 'signup' | 'reset' | 'update_password'
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  if (!isOpen) return null;

  const configured = isSupabaseConfigured();

  const resetForm = () => {
    setEmail('');
    setPassword('');
    setConfirmPassword('');
    setErrorMsg('');
    setSuccessMsg('');
  };

  const handleModeSwitch = (newMode) => {
    setErrorMsg('');
    setSuccessMsg('');
    setMode(newMode);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMsg('');
    setSuccessMsg('');

    if (!configured) {
      setErrorMsg('Supabase is not configured. Please add VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY to your .env file.');
      return;
    }

    if (mode !== 'update_password' && (!email || !email.includes('@'))) {
      setErrorMsg('Please enter a valid email address.');
      return;
    }

    if (mode === 'signup' || mode === 'update_password') {
      if (password.length < 6) {
        setErrorMsg('Password must be at least 6 characters long.');
        return;
      }
      if (password !== confirmPassword) {
        setErrorMsg('Passwords do not match.');
        return;
      }
    }

    setLoading(true);

    try {
      if (mode === 'signin') {
        const { data, error } = await supabase.auth.signInWithPassword({
          email: email.trim(),
          password,
        });
        if (error) throw error;
        setSuccessMsg('Successfully signed in.');
        setTimeout(() => {
          onAuthSuccess(data.user);
          onClose();
        }, 600);
      } else if (mode === 'signup') {
        const { data, error } = await supabase.auth.signUp({
          email: email.trim(),
          password,
        });
        if (error) throw error;
        if (data.session) {
          setSuccessMsg('Account created and signed in successfully!');
          setTimeout(() => {
            onAuthSuccess(data.user);
            onClose();
          }, 700);
        } else {
          setSuccessMsg('Account created! Please check your email to confirm registration before signing in.');
        }
      } else if (mode === 'reset') {
        const { error } = await supabase.auth.resetPasswordForEmail(email.trim(), {
          redirectTo: `${window.location.origin}/#reset-password`,
        });
        if (error) throw error;
        setSuccessMsg('Password reset instructions have been dispatched to your email.');
      } else if (mode === 'update_password') {
        const { data, error } = await supabase.auth.updateUser({
          password,
        });
        if (error) throw error;
        setSuccessMsg('Password updated successfully!');
        setTimeout(() => {
          onAuthSuccess(data.user);
          onClose();
        }, 700);
      }
    } catch (err) {
      setErrorMsg(err.message || 'An unexpected error occurred during authentication.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-[#030014]/90 backdrop-blur-md flex items-center justify-center p-4">
      <div className="w-full max-w-md p-6 sm:p-8 rounded-3xl border border-white/10 bg-[#0d0929]/95 backdrop-blur-2xl shadow-2xl relative space-y-6 animate-float">
        
        {/* Close Button */}
        <button
          onClick={() => {
            resetForm();
            onClose();
          }}
          className="absolute top-5 right-5 p-2 rounded-xl bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white transition-all cursor-pointer"
          aria-label="Close authentication modal"
        >
          <X className="w-4 h-4" />
        </button>

        {/* Modal Header */}
        <div className="text-center space-y-2">
          <div className="w-12 h-12 rounded-xl bg-gradient-to-tr from-cyan-500/20 to-purple-500/20 border border-cyan-500/30 flex items-center justify-center mx-auto shadow-[0_0_15px_rgba(6,182,212,0.15)]">
            <ShieldCheck className="w-6 h-6 text-cyan-400" />
          </div>
          <h3 className="text-2xl font-bold font-outfit text-white">
            {mode === 'signin' && 'User Sign In'}
            {mode === 'signup' && 'Create Account'}
            {mode === 'reset' && 'Reset Password'}
            {mode === 'update_password' && 'Set New Password'}
          </h3>
          <p className="text-xs text-slate-400 max-w-xs mx-auto">
            {mode === 'signin' && 'Sign in to access your personal activity telemetry and secured records.'}
            {mode === 'signup' && 'Register for a personal account protected by Supabase Row Level Security.'}
            {mode === 'reset' && 'Enter your email address to receive a secure password recovery link.'}
            {mode === 'update_password' && 'Enter your new password to complete recovery.'}
          </p>
        </div>

        {/* Unconfigured Supabase Banner */}
        {!configured ? (
          <div className="p-4 rounded-2xl border border-amber-500/30 bg-amber-950/20 space-y-3 text-left">
            <div className="flex items-center space-x-2 text-amber-300 font-bold text-xs">
              <AlertCircle className="w-4 h-4 shrink-0 text-amber-400" />
              <span>Supabase Not Configured</span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              Real user authentication requires Supabase environment variables. To configure:
            </p>
            <ol className="text-[11px] text-slate-400 space-y-1 list-decimal list-inside font-mono bg-black/40 p-2.5 rounded-lg border border-white/5">
              <li>Add <span className="text-cyan-300">VITE_SUPABASE_URL</span> to .env</li>
              <li>Add <span className="text-cyan-300">VITE_SUPABASE_ANON_KEY</span> to .env</li>
              <li>Run <span className="text-purple-300">supabase/schema.sql</span> in Supabase SQL Editor</li>
            </ol>
            <div className="flex items-center space-x-1.5 text-[11px] text-amber-400 font-medium">
              <FileCode2 className="w-3.5 h-3.5" />
              <span>See .env.example and supabase/schema.sql</span>
            </div>
            <button
              onClick={onClose}
              className="w-full py-2.5 rounded-xl bg-white/10 hover:bg-white/15 text-white font-semibold text-xs cursor-pointer transition-all"
            >
              Continue Viewing Public Research Pages
            </button>
          </div>
        ) : (
          <>
            {/* Status Messages */}
            {errorMsg && (
              <div className="p-3 rounded-xl bg-red-950/30 border border-red-500/30 text-red-300 text-xs flex items-center space-x-2">
                <AlertCircle className="w-4 h-4 shrink-0 text-red-400" />
                <span>{errorMsg}</span>
              </div>
            )}

            {successMsg && (
              <div className="p-3 rounded-xl bg-emerald-950/30 border border-emerald-500/30 text-emerald-300 text-xs flex items-center space-x-2">
                <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
                <span>{successMsg}</span>
              </div>
            )}

            {/* Form */}
            <form onSubmit={handleSubmit} className="space-y-4">
              
              {/* Email */}
              {mode !== 'update_password' && (
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold text-slate-400 block text-left">Email Address</label>
                  <div className="relative">
                    <Mail className="w-4 h-4 text-slate-400 absolute left-3.5 top-3.5" />
                    <input
                      type="email"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm transition-all"
                      placeholder="user@example.com"
                      required
                    />
                  </div>
                </div>
              )}

              {/* Password */}
              {mode !== 'reset' && (
                <div className="space-y-1.5">
                  <div className="flex justify-between items-center">
                    <label className="text-xs font-semibold text-slate-400">Password</label>
                    {mode === 'signin' && (
                      <button
                        type="button"
                        onClick={() => handleModeSwitch('reset')}
                        className="text-[11px] text-cyan-400 hover:text-cyan-300 cursor-pointer"
                      >
                        Forgot password?
                      </button>
                    )}
                  </div>
                  <div className="relative">
                    <KeyRound className="w-4 h-4 text-slate-400 absolute left-3.5 top-3.5" />
                    <input
                      type={showPassword ? 'text' : 'password'}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      className="w-full pl-10 pr-10 py-2.5 rounded-xl bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm transition-all"
                      placeholder="••••••••"
                      required
                    />
                    <button
                      type="button"
                      onClick={() => setShowPassword(!showPassword)}
                      className="absolute right-3.5 top-3 text-slate-400 hover:text-white cursor-pointer"
                      tabIndex={-1}
                    >
                      {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                    </button>
                  </div>
                </div>
              )}

              {/* Confirm Password for Sign Up and Update Password */}
              {(mode === 'signup' || mode === 'update_password') && (
                <div className="space-y-1.5">
                  <label className="text-xs font-semibold text-slate-400 block text-left">Confirm Password</label>
                  <div className="relative">
                    <Lock className="w-4 h-4 text-slate-400 absolute left-3.5 top-3.5" />
                    <input
                      type={showPassword ? 'text' : 'password'}
                      value={confirmPassword}
                      onChange={(e) => setConfirmPassword(e.target.value)}
                      className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm transition-all"
                      placeholder="••••••••"
                      required
                    />
                  </div>
                </div>
              )}

              {/* Submit Button */}
              <button
                type="submit"
                disabled={loading}
                className="w-full py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-sm shadow-lg shadow-cyan-500/20 cursor-pointer transition-all flex items-center justify-center space-x-2 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Authenticating...</span>
                  </>
                ) : (
                  <>
                    <span>
                      {mode === 'signin' && 'Sign In'}
                      {mode === 'signup' && 'Create Account'}
                      {mode === 'reset' && 'Send Reset Link'}
                      {mode === 'update_password' && 'Update Password'}
                    </span>
                    <ArrowRight className="w-4 h-4" />
                  </>
                )}
              </button>
            </form>

            {/* Mode Switchers */}
            <div className="pt-2 border-t border-white/5 text-center text-xs text-slate-400 space-y-2">
              {mode === 'signin' ? (
                <div>
                  Don&apos;t have an account?{' '}
                  <button
                    onClick={() => handleModeSwitch('signup')}
                    className="text-cyan-400 hover:text-cyan-300 font-semibold cursor-pointer underline ml-1"
                  >
                    Sign Up
                  </button>
                </div>
              ) : (
                <div>
                  Already have an account?{' '}
                  <button
                    onClick={() => handleModeSwitch('signin')}
                    className="text-cyan-400 hover:text-cyan-300 font-semibold cursor-pointer underline ml-1"
                  >
                    Sign In
                  </button>
                </div>
              )}
            </div>
          </>
        )}

      </div>
    </div>
  );
}
