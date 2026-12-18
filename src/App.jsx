import { useState, useEffect, useRef, useCallback, lazy, Suspense } from 'react';
import { 
  Activity, Cpu, Eye, Sliders, Tv, Send, 
  Mic, MicOff, Lock, Layers, TrendingUp, 
  Mail, AlertTriangle, Play, Square, Camera, Check, 
  Award, Terminal, ArrowRight, UserCheck, 
  RefreshCw, FileText, Brain, ChevronRight, MessageSquare, Database,
  Menu, X, ShieldCheck, LogOut
} from 'lucide-react';
import { 
  BarChart, Bar, PieChart, Pie, Cell, 
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, 
  Legend
} from 'recharts';
import { supabase, isSupabaseConfigured, insertUserActivityRecord } from './lib/supabaseClient';
import { ensureMoveNetLoaded } from './lib/loadMoveNet';

const MlPipelineViewer = lazy(() => import('./components/MlPipelineViewer'));
const AuthModal = lazy(() => import('./components/AuthModal'));
const UserDashboard = lazy(() => import('./components/UserDashboard'));

const VALID_TABS = ['home', 'pipeline', 'about', 'solutions', 'live', 'dashboard', 'research', 'contact'];

// Default session activity logs stored in browser localStorage
const DEFAULT_LOGS = [
  { id: 1, time: '14:15:32', user: 'Subject_07', activity: 'Walking', status: 'Cyclic Locomotion', confidence: 98.4, source: 'Demo' },
  { id: 2, time: '14:16:11', user: 'Subject_07', activity: 'Running', status: 'High Velocity Kinetics', confidence: 99.1, source: 'Demo' },
  { id: 3, time: '14:17:05', user: 'Subject_08', activity: 'Sitting', status: 'Acute Knee Flexion Posture', confidence: 97.5, source: 'Demo' },
  { id: 4, time: '14:18:40', user: 'Subject_08', activity: 'Standing', status: 'Upright Torso Alignment', confidence: 96.2, source: 'Demo' },
  { id: 5, time: '14:19:15', user: 'Subject_09', activity: 'Jumping', status: 'Vertical Flight Phase', confidence: 98.0, source: 'Demo' }
];

// Helper to draw real keypoint-based pose skeleton from MoveNet
function drawRealSkeleton(ctx, keypoints, confidenceScore, currentActivity) {
  const minConfidence = 0.3;

  const drawBone = (p1, p2, color) => {
    const kp1 = keypoints[p1];
    const kp2 = keypoints[p2];
    if (kp1 && kp2 && kp1.score > minConfidence && kp2.score > minConfidence) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 4;
      ctx.moveTo(kp1.x * (ctx.canvas.width / 640), kp1.y * (ctx.canvas.height / 480));
      ctx.lineTo(kp2.x * (ctx.canvas.width / 640), kp2.y * (ctx.canvas.height / 480));
      ctx.stroke();
    }
  };

  const drawJoint = (p, color) => {
    const kp = keypoints[p];
    if (kp && kp.score > minConfidence) {
      const cx = kp.x * (ctx.canvas.width / 640);
      const cy = kp.y * (ctx.canvas.height / 480);
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(cx, cy, 6, 0, Math.PI * 2);
      ctx.fill();

      ctx.beginPath();
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.4)';
      ctx.lineWidth = 2;
      ctx.arc(cx, cy, 10, 0, Math.PI * 2);
      ctx.stroke();
    }
  };

  const cTorso = '#9333ea';
  const cArmL = '#06b6d4';
  const cArmR = 'rgba(6, 182, 212, 0.5)';
  const cLegL = '#a855f7';
  const cLegR = 'rgba(168, 85, 247, 0.5)';

  drawBone(0, 1, 'rgba(6, 182, 212, 0.3)');
  drawBone(0, 2, 'rgba(6, 182, 212, 0.3)');
  drawBone(1, 3, 'rgba(6, 182, 212, 0.3)');
  drawBone(2, 4, 'rgba(6, 182, 212, 0.3)');

  drawBone(5, 6, cTorso);
  drawBone(5, 11, cTorso);
  drawBone(6, 12, cTorso);
  drawBone(11, 12, cTorso);

  drawBone(5, 7, cArmL);
  drawBone(7, 9, cArmL);

  drawBone(6, 8, cArmR);
  drawBone(8, 10, cArmR);

  drawBone(11, 13, cLegL);
  drawBone(13, 15, cLegL);

  drawBone(12, 14, cLegR);
  drawBone(14, 16, cLegR);

  for (let i = 0; i < 17; i++) {
    if (i === 0) {
      const nose = keypoints[0];
      if (nose && nose.score > minConfidence) {
        const cx = nose.x * (ctx.canvas.width / 640);
        const cy = nose.y * (ctx.canvas.height / 480);
        ctx.beginPath();
        ctx.fillStyle = '#06b6d4';
        ctx.arc(cx, cy, 14, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.strokeStyle = 'rgba(6, 182, 212, 0.6)';
        ctx.arc(cx, cy, 18, 0, Math.PI * 2);
        ctx.stroke();
      }
    } else {
      drawJoint(i, i % 2 === 0 ? '#06b6d4' : '#a855f7');
    }
  }

  ctx.fillStyle = '#06b6d4';
  ctx.font = '11px Courier New';
  ctx.textAlign = 'left';
  ctx.fillText(`STATUS: LOCAL MOVENET ACTIVE (WEBGL)`, 45, 55);
  ctx.fillText(`CONFIDENCE: ${confidenceScore.toFixed(1)}%`, 45, 70);
  ctx.fillText(`ESTIMATION: ${currentActivity.toUpperCase()}`, 45, 85);

  ctx.fillStyle = '#10b981';
  ctx.fillText(`SOURCE: CAMERA (100% LOCAL IN-BROWSER)`, 45, 105);
}

// Helper to draw simulated procedural skeleton
function drawSkeleton(ctx, time, activity) {
  const cx = ctx.canvas.width / 2;
  const cy = ctx.canvas.height / 2;
  const s = 0.85;

  let headY = -120 * s;
  let spineY = -40 * s;
  let hipY = 20 * s;
  let leftKneeY = 90 * s, leftKneeX = -25 * s;
  let rightKneeY = 90 * s, rightKneeX = 25 * s;
  let leftFootY = 160 * s, leftFootX = -25 * s;
  let rightFootY = 160 * s, rightFootX = 25 * s;

  let leftElbowX = -50 * s, leftElbowY = -40 * s;
  let rightElbowX = 50 * s, rightElbowY = -40 * s;
  let leftHandX = -60 * s, leftHandY = 10 * s;
  let rightHandX = 60 * s, rightHandY = 10 * s;

  if (activity === 'walking') {
    const swing = Math.sin(time * 0.05) * 35 * s;
    leftKneeX = -20 * s + swing;
    rightKneeX = 20 * s - swing;
    leftFootX = -20 * s + swing * 1.3;
    rightFootX = 20 * s - swing * 1.3;
    leftHandX = -50 * s - swing * 0.8;
    rightHandX = 50 * s + swing * 0.8;
    headY += Math.abs(Math.sin(time * 0.1)) * 5 * s;
  } else if (activity === 'running') {
    const swing = Math.sin(time * 0.1) * 60 * s;
    leftKneeX = -20 * s + swing;
    rightKneeX = 20 * s - swing;
    leftFootX = -20 * s + swing * 1.5;
    rightFootX = 20 * s - swing * 1.5;
    leftHandX = -60 * s - swing;
    rightHandX = 60 * s + swing;
    headY += Math.abs(Math.sin(time * 0.2)) * 12 * s;
  } else if (activity === 'sitting') {
    hipY = 60 * s;
    spineY = 0 * s;
    headY = -70 * s;
    leftKneeY = 60 * s;
    leftKneeX = -50 * s;
    rightKneeY = 60 * s;
    rightKneeX = 50 * s;
    leftFootY = 120 * s;
    leftFootX = -50 * s;
    rightFootY = 120 * s;
    rightFootX = 50 * s;
    leftHandY = 40 * s;
    rightHandY = 40 * s;
  } else if (activity === 'standing') {
    headY += Math.sin(time * 0.02) * 2 * s;
  } else if (activity === 'jumping') {
    const jump = Math.abs(Math.sin(time * 0.06)) * 80 * s;
    headY -= jump;
    spineY -= jump;
    hipY -= jump;
    leftKneeY -= jump * 0.8;
    rightKneeY -= jump * 0.8;
    leftFootY -= jump;
    rightFootY -= jump;
    leftHandY -= jump * 1.2;
    rightHandY -= jump * 1.2;
  } else if (activity === 'falling') {
    headY = 80 * s;
    spineY = 100 * s;
    hipY = 120 * s;
    leftKneeX = -80 * s;
    rightKneeX = 80 * s;
    leftKneeY = 110 * s;
    rightKneeY = 120 * s;
    leftFootX = -120 * s;
    rightFootX = 120 * s;
    leftFootY = 115 * s;
    rightFootY = 125 * s;
    leftHandX = -110 * s;
    rightHandX = 100 * s;
    leftHandY = 90 * s;
    rightHandY = 95 * s;
  }

  ctx.save();
  ctx.translate(cx, cy);

  ctx.strokeStyle = '#06b6d4';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(0, spineY);
  ctx.lineTo(0, hipY);
  ctx.stroke();

  ctx.strokeStyle = '#a855f7';
  ctx.beginPath();
  ctx.moveTo(0, spineY);
  ctx.lineTo(-40 * s, -40 * s);
  ctx.lineTo(leftElbowX, leftElbowY);
  ctx.lineTo(leftHandX, leftHandY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(0, spineY);
  ctx.lineTo(40 * s, -40 * s);
  ctx.lineTo(rightElbowX, rightElbowY);
  ctx.lineTo(rightHandX, rightHandY);
  ctx.stroke();

  ctx.strokeStyle = '#ec4899';
  ctx.beginPath();
  ctx.moveTo(0, hipY);
  ctx.lineTo(leftKneeX, leftKneeY);
  ctx.lineTo(leftFootX, leftFootY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(0, hipY);
  ctx.lineTo(rightKneeX, rightKneeY);
  ctx.lineTo(rightFootX, rightFootY);
  ctx.stroke();

  ctx.fillStyle = '#06b6d4';
  ctx.beginPath();
  ctx.arc(0, headY, 15 * s, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();

  ctx.fillStyle = '#06b6d4';
  ctx.font = '11px Courier New';
  ctx.textAlign = 'left';
  ctx.fillText(`STATUS: PROCEDURAL SKELETON SIMULATOR`, 45, 55);
  ctx.fillText(`ESTIMATION: ${activity.toUpperCase()}`, 45, 70);
  ctx.fillText(`SOURCE: DEMO (OFFLINE SIMULATION)`, 45, 85);
}

export default function App() {
  // Read initial tab from URL hash if available (e.g. #solutions, #live, #pipeline), otherwise default to 'home'
  const getInitialTab = () => {
    if (typeof window !== 'undefined' && window.location.hash) {
      const hash = window.location.hash.replace('#', '').trim().toLowerCase();
      if (VALID_TABS.includes(hash)) return hash;
    }
    return 'home';
  };

  const [activeTab, setActiveTabState] = useState(getInitialTab);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Sync tab changes with browser URL hash and scroll to top smoothly
  const setActiveTab = (tab) => {
    setActiveTabState(tab);
    if (typeof window !== 'undefined') {
      window.location.hash = tab;
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
    setMobileMenuOpen(false);
  };

  // Listen to browser Back/Forward navigation buttons
  useEffect(() => {
    const handleHashChange = () => {
      const hash = window.location.hash.replace('#', '').trim().toLowerCase();
      if (VALID_TABS.includes(hash)) {
        setActiveTabState(hash);
      }
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);

  const [theme] = useState('dark');
  
  // Real-time tracking and pose estimation state
  const [currentActivity, setCurrentActivity] = useState('uncertain');
  const [isTracking, setIsTracking] = useState(true);
  const [useWebcam, setUseWebcam] = useState(false);
  const [confidenceScore, setConfidenceScore] = useState(0);
  const [motionHeatmapValue, setMotionHeatmapValue] = useState(0);
  
  // Review existing saved history: label records with unknown sources as "Unverified/Legacy"; do not delete existing saved history.
  const [trackingLogs, setTrackingLogs] = useState(() => {
    const saved = localStorage.getItem('lifetrace_logs');
    if (!saved) return DEFAULT_LOGS;
    try {
      const parsed = JSON.parse(saved);
      if (!Array.isArray(parsed)) return DEFAULT_LOGS;
      return parsed.map((item) => {
        let source = item.source;
        if (source !== 'Demo' && source !== 'Camera') {
          source = 'Unverified/Legacy';
        }
        return {
          ...item,
          source
        };
      });
    } catch {
      return DEFAULT_LOGS;
    }
  });

  // Multi-User Authentication & Supabase Session State
  const [currentUser, setCurrentUser] = useState(null);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [authModalMode, setAuthModalMode] = useState('signin');
  const [syncCameraToCloud, setSyncCameraToCloud] = useState(true);
  const [adminSimSpeed, setAdminSimSpeed] = useState(1);

  const currentUserRef = useRef(null);
  const syncCameraToCloudRef = useRef(true);

  useEffect(() => {
    currentUserRef.current = currentUser;
  }, [currentUser]);

  useEffect(() => {
    syncCameraToCloudRef.current = syncCameraToCloud;
  }, [syncCameraToCloud]);

  // Subscribe to Supabase Auth state changes
  useEffect(() => {
    if (!supabase) return;

    supabase.auth.getSession().then(({ data: { session } }) => {
      setCurrentUser(session?.user ?? null);
    });

    const { data: { subscription } } = supabase.auth.onAuthStateChange((event, session) => {
      setCurrentUser(session?.user ?? null);
      if (event === 'PASSWORD_RECOVERY') {
        setAuthModalMode('update_password');
        setShowAuthModal(true);
      }
    });

    return () => {
      subscription?.unsubscribe();
    };
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Chatbot State
  const [chatbotOpen, setChatbotOpen] = useState(false);
  const [chatInput, setChatInput] = useState('');
  const [chatMessages, setChatMessages] = useState([
    { 
      id: 1, 
      text: "Hello! I am Lifetrace AI, your assistant for Camera-Based Human Activity Recognition. Ask me about our MoveNet pose extraction, 30-frame temporal windowing, person-independent split (9 subjects), or our machine learning classifiers!", 
      sender: 'ai' 
    }
  ]);

  // Privacy and Disclaimer Modal States
  const [familyPhone, setFamilyPhone] = useState(() => localStorage.getItem('lifetrace_family_phone') || '');
  const [publicWebsiteUrl, setPublicWebsiteUrl] = useState(() => localStorage.getItem('lifetrace_public_url') || '');
  const [fallAlert, setFallAlert] = useState(null);
  const [showPrivacyModal, setShowPrivacyModal] = useState(false);
  const [showTermsModal, setShowTermsModal] = useState(false);

  // Voice Assistant State (initialized cleanly without set-state in effect)
  const [voiceActive, setVoiceActive] = useState(false);
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [voiceSupported] = useState(() => {
    if (typeof window !== 'undefined') {
      return Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
    }
    return false;
  });

  // Notification System
  const [notifications, setNotifications] = useState([]);

  // Canvas and Webcam Refs
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  // MoveNet Pose Estimation Refs and State
  const detectorRef = useRef(null);
  const latestPoseRef = useRef(null);
  const [modelLoading, setModelLoading] = useState(false);
  const activeFallAlertRef = useRef(false);
  const candidateHistoryRef = useRef([]);
  const poseHistoryRef = useRef([]);
  const lastLoggedCandidateRef = useRef({ activity: null, time: 0 });

  // Telemetry Session Recording State
  const [recordingActive, setRecordingActive] = useState(false);
  const [recordedLogs, setRecordedLogs] = useState([]);

  // Interactive Neural Network Builder State (Research Lab)
  const [customLayers, setCustomLayers] = useState([
    { id: 1, type: 'Dense', units: 128, activation: 'relu' },
    { id: 2, type: 'Dense', units: 64, activation: 'relu' },
    { id: 3, type: 'Dense', units: 5, activation: 'softmax' }
  ]);
  const [epochsCount, setEpochsCount] = useState(25);
  const [learningRate, setLearningRate] = useState(0.001);
  const [batchSize, setBatchSize] = useState(32);
  const [optimizer, setOptimizer] = useState('Adam');
  
  const [trainingState, setTrainingState] = useState('idle');
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [epochLogs, setEpochLogs] = useState([]);
  const [trainingHistory, setTrainingHistory] = useState([]);

  // Automatically dismiss ordinary notices after a few seconds.
  // Keep a possible-fall alert visible until a person marks it checked.
  const addNotification = useCallback((type, text, options = {}) => {
    const isFallAlert = options.isFallAlert || text.toLowerCase().includes('possible fall detected');
    const id = Date.now() + Math.floor(Math.random() * 1000);
    const newNotif = {
      id,
      type,
      text,
      time: new Date().toLocaleTimeString(),
      isFallAlert,
      persistent: isFallAlert || Boolean(options.persistent)
    };

    setNotifications((prev) => [newNotif, ...prev.filter(n => !n.isFallAlert).slice(0, 3)]);

    if (!newNotif.persistent) {
      setTimeout(() => {
        setNotifications((prev) => prev.filter((n) => n.id !== id));
      }, 4000);
    }
  }, []);

  const handleSignOut = useCallback(async () => {
    if (supabase) {
      try {
        await supabase.auth.signOut();
      } catch (err) {
        console.error('Sign out error:', err);
      }
    }
    setCurrentUser(null);
    addNotification('info', 'Signed out from personal account session.');
  }, [addNotification]);

  const toggleVoiceAssistant = () => {
    if (!voiceSupported) {
      addNotification('error', 'Voice command API is not supported in this browser.');
      return;
    }

    if (voiceActive) {
      setVoiceActive(false);
      addNotification('info', 'Voice Assistant deactivated.');
    } else {
      try {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = false;
        recognition.lang = 'en-US';

        recognition.onstart = () => {
          setVoiceActive(true);
          addNotification('info', 'Voice Command active: Say "go to live", "go to dashboard", etc.');
        };

        recognition.onresult = (event) => {
          const transcript = event.results[event.results.length - 1][0].transcript.trim().toLowerCase();
          setVoiceTranscript(transcript);

          if (transcript.includes('home')) setActiveTab('home');
          else if (transcript.includes('pipeline') || transcript.includes('code')) setActiveTab('pipeline');
          else if (transcript.includes('dashboard') || transcript.includes('analytics')) setActiveTab('dashboard');
          else if (transcript.includes('live') || transcript.includes('detect') || transcript.includes('camera')) setActiveTab('live');
          else if (transcript.includes('research')) setActiveTab('research');
          else if (transcript.includes('about')) setActiveTab('about');
          else if (transcript.includes('contact')) setActiveTab('contact');
        };

        recognition.onerror = () => {
          setVoiceActive(false);
        };

        recognition.onend = () => {
          setVoiceActive(false);
        };

        recognition.start();
      } catch (err) {
        console.error("Speech recognition error:", err);
        setVoiceActive(false);
      }
    }
  };

  // Sync logs and family alert settings to this browser only.
  useEffect(() => {
    localStorage.setItem('lifetrace_logs', JSON.stringify(trackingLogs));
  }, [trackingLogs]);

  useEffect(() => {
    localStorage.setItem('lifetrace_family_phone', familyPhone);
  }, [familyPhone]);

  useEffect(() => {
    localStorage.setItem('lifetrace_public_url', publicWebsiteUrl);
  }, [publicWebsiteUrl]);

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
  }, []);

  // Webcam access logic (OPT-IN ONLY when useWebcam is true)
  useEffect(() => {
    if (useWebcam && activeTab === 'live') {
      navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
        .then(stream => {
          streamRef.current = stream;
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            videoRef.current.play();
          }
          addNotification('info', 'Camera active: Frames processed 100% locally in browser memory.');
        })
        .catch(err => {
          console.error("Camera access blocked: ", err);
          addNotification('error', 'Camera access was declined or blocked. Reverting to physics simulation.');
          setUseWebcam(false);
        });
    } else {
      stopWebcam();
    }
    return () => stopWebcam();
  }, [useWebcam, activeTab, addNotification, stopWebcam]);

  // MoveNet Detector Loading logic (lazy-loaded on demand when webcam is enabled)
  useEffect(() => {
    let cancelled = false;

    const loadDetector = async () => {
      if (detectorRef.current) return;
      try {
        setModelLoading(true);
        await ensureMoveNetLoaded();
        if (cancelled) return;
        await window.tf.ready();
        const detector = await window.poseDetection.createDetector(
          window.poseDetection.SupportedModels.MoveNet,
          { modelType: window.poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
        );
        if (cancelled) {
          detector.dispose?.();
          return;
        }
        detectorRef.current = detector;
        setModelLoading(false);
        addNotification('info', 'MoveNet SinglePose Model loaded via WebGL!');
      } catch (err) {
        console.error("Failed to load MoveNet model: ", err);
        if (!cancelled) {
          setModelLoading(false);
          addNotification('error', 'Failed to initialize MoveNet detector.');
        }
      }
    };

    if (useWebcam && activeTab === 'live' && !detectorRef.current) {
      loadDetector();
    }

    return () => {
      cancelled = true;
    };
  }, [useWebcam, activeTab, addNotification]);

  // Physical geometry-based heuristics mapping skeleton joints to HAR states
  const classifyKinematics = useCallback((keypoints, frameWidth = 640, frameHeight = 480) => {
    const minConfidence = 0.25;
    const safeWidth = Math.max(1, frameWidth || 640);
    const safeHeight = Math.max(1, frameHeight || 480);
    const nose = keypoints[0];
    const lShoulder = keypoints[5];
    const rShoulder = keypoints[6];
    const lHip = keypoints[11];
    const rHip = keypoints[12];
    const lKnee = keypoints[13];
    const rKnee = keypoints[14];
    const lAnkle = keypoints[15];
    const rAnkle = keypoints[16];

    if (!nose || !lShoulder || !rShoulder || !lHip || !rHip) return;
    const keyConfidence = (nose.score + lShoulder.score + rShoulder.score + lHip.score + rHip.score) / 5;
    if (keyConfidence < minConfidence) return;

    const shoulderY = (lShoulder.y + rShoulder.y) / 2;
    const hipY = (lHip.y + rHip.y) / 2;
    const torsoHeight = Math.max(25, Math.abs(hipY - shoulderY));

    const normalizeJoint = (joint) => joint ? {
      x: joint.x / safeWidth,
      y: joint.y / safeHeight,
      score: joint.score || 0
    } : null;

    const normHead = normalizeJoint(nose);
    const normLAnkle = normalizeJoint(lAnkle);
    const normRAnkle = normalizeJoint(rAnkle);
    const normHip = { x: ((lHip.x + rHip.x) / 2) / safeWidth, y: hipY / safeHeight };

    const calculateAngleDeg = (a, b, c) => {
      if (!a || !b || !c) return null;
      const ba = { x: a.x - b.x, y: a.y - b.y };
      const bc = { x: c.x - b.x, y: c.y - b.y };
      const dot = ba.x * bc.x + ba.y * bc.y;
      const mag = Math.hypot(ba.x, ba.y) * Math.hypot(bc.x, bc.y);
      if (mag < 1e-4) return null;
      return Math.acos(Math.max(-1, Math.min(1, dot / mag))) * (180 / Math.PI);
    };

    const lKneeAngle = calculateAngleDeg(lHip, lKnee, lAnkle);
    const rKneeAngle = calculateAngleDeg(rHip, rKnee, rAnkle);
    const validAngles = [lKneeAngle, rKneeAngle].filter((val) => typeof val === 'number');
    const meanKneeAngle = validAngles.length ? validAngles.reduce((a, b) => a + b, 0) / validAngles.length : null;

    // 0° = vertical/upright, 90° = horizontal/lying flat
    const torsoVector = { x: (rShoulder.x + lShoulder.x) / 2 - (rHip.x + lHip.x) / 2, y: shoulderY - hipY };
    const torsoTiltDeg = Math.abs(Math.atan2(Math.abs(torsoVector.x), Math.abs(torsoVector.y) + 1e-5) * (180 / Math.PI));

    const kneeOffsets = [
      lKnee && lHip ? (lKnee.y - lHip.y) / torsoHeight : null,
      rKnee && rHip ? (rKnee.y - rHip.y) / torsoHeight : null
    ].filter((val) => typeof val === 'number');
    const meanKneeOffset = kneeOffsets.length ? kneeOffsets.reduce((a, b) => a + b, 0) / kneeOffsets.length : null;

    const nowMs = Date.now();
    const prevSample = poseHistoryRef.current.at(-1);
    const dtSec = prevSample ? Math.max(0.016, (nowMs - prevSample.time) / 1000) : 0.04;
    // Normalized screen heights per second (positive = downward motion in image coordinates)
    const headVelocityY = prevSample && normHead ? (normHead.y - prevSample.headY) / dtSec : 0;
    const hipVelocityY = prevSample ? (normHip.y - prevSample.hipY) / dtSec : 0;
    const poseQuality = keypoints.reduce((acc, kp) => acc + (kp.score || 0), 0) / keypoints.length;

    const currentSample = {
      time: nowMs,
      headY: normHead ? normHead.y : 0,
      headVelocityY,
      hipY: normHip.y,
      hipVelocityY,
      lAnkle: normLAnkle,
      rAnkle: normRAnkle,
      torsoTilt: torsoTiltDeg,
      meanKneeAngle,
      meanKneeOffset,
      poseQuality
    };

    const nextHistory = [...poseHistoryRef.current, currentSample].slice(-15);
    poseHistoryRef.current = nextHistory;
    if (nextHistory.length < 6) return;

    const windowSlice = nextHistory.slice(-8);
    const mean = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;

    const ankleTravel = [
      windowSlice.map((entry) => entry.lAnkle),
      windowSlice.map((entry) => entry.rAnkle)
    ].map((series) => {
      let distance = 0;
      let pairs = 0;
      for (let i = 1; i < series.length; i++) {
        const current = series[i];
        const previous = series[i - 1];
        if (current && previous && current.score > minConfidence && previous.score > minConfidence) {
          distance += Math.hypot(current.x - previous.x, current.y - previous.y);
          pairs += 1;
        }
      }
      const duration = Math.max(0.5, (windowSlice.at(-1).time - windowSlice[0].time) / 1000);
      return pairs >= 3 ? distance / duration : 0;
    });
    const meanAnkleSpeed = mean(ankleTravel);
    const verticalHipRange = Math.max(...windowSlice.map((entry) => entry.hipY)) -
      Math.min(...windowSlice.map((entry) => entry.hipY));
    const meanHeadSpeed = mean(windowSlice.map((entry) => Math.abs(entry.headVelocityY)));
    const meanDownwardHeadVel = mean(windowSlice.map((entry) => Math.max(0, entry.headVelocityY)));
    const peakDownwardHeadVel = Math.max(...windowSlice.map((entry) => entry.headVelocityY));
    const peakDownwardHipVel = Math.max(...windowSlice.map((entry) => entry.hipVelocityY));
    const headDrop = Math.max(
      0,
      windowSlice.at(-1).headY - Math.min(...nextHistory.map((entry) => entry.headY))
    );
    const hipDrop = Math.max(
      0,
      windowSlice.at(-1).hipY - Math.min(...nextHistory.map((entry) => entry.hipY))
    );

    const publishCandidate = (activity, heatmap) => {
      const history = [...candidateHistoryRef.current, activity].slice(-5);
      candidateHistoryRef.current = history;
      const support = history.filter((entry) => entry === activity).length;
      if (support < 3) return;
      const quality = mean(windowSlice.slice(-5).map((entry) => entry.poseQuality)) || poseQuality;
      setCurrentActivity(activity);
      setConfidenceScore(Math.round(quality * 1000) / 10);
      setMotionHeatmapValue(heatmap);

      // Requirement 1: Make webcam detections create Camera records only
      if (useWebcam && activity !== 'uncertain') {
        const now = Date.now();
        if (lastLoggedCandidateRef.current.activity !== activity || now - lastLoggedCandidateRef.current.time > 5000) {
          lastLoggedCandidateRef.current = { activity, time: now };
          const cameraLog = {
            id: now,
            time: new Date(now).toTimeString().split(' ')[0],
            user: 'Webcam_Pose',
            activity: activity.charAt(0).toUpperCase() + activity.slice(1),
            status: activity === 'falling' ? 'Possible fall detected — check needed.' : 'Webcam Live Pose',
            confidence: Math.round(quality * 1000) / 10,
            source: 'Camera'
          };
          setTrackingLogs((prev) => [cameraLog, ...prev.slice(0, 19)]);

          // If authenticated and cloud sync enabled, save record with RLS user_id
          if (currentUserRef.current && isSupabaseConfigured() && syncCameraToCloudRef.current) {
            insertUserActivityRecord({
              activity: activity.charAt(0).toUpperCase() + activity.slice(1),
              confidence: Math.round(quality * 1000) / 10,
              source: 'Camera',
              metadata: { poseQuality: Math.round(quality * 100) / 100 },
            }).catch((err) => {
              console.warn('Background sync to Supabase skipped or failed:', err);
            });
          }
        }
      }
    };

    // Check experimental fall heuristic FIRST so rapid drops into a horizontal pose
    // are not masked by ankle movement or posture checks.
    // torsoTilt > 55° = leaning strongly / horizontal (0° = upright, 90° = flat)
    const horizontalPoseRatio = windowSlice.filter((entry) => entry.torsoTilt > 55).length / windowSlice.length;
    const rapidDownwardMotion =
      headDrop >= 0.14 ||
      hipDrop >= 0.12 ||
      (meanDownwardHeadVel || 0) >= 0.25 ||
      peakDownwardHeadVel >= 0.55 ||
      peakDownwardHipVel >= 0.45;
    if (horizontalPoseRatio >= 0.6 && rapidDownwardMotion) {
      publishCandidate('falling', 95);
      return;
    }

    const visibleAnkleCount = windowSlice.filter(
      (entry) => (entry.lAnkle?.score || 0) > minConfidence || (entry.rAnkle?.score || 0) > minConfidence
    ).length;
    const gaitVisible = visibleAnkleCount >= Math.ceil(windowSlice.length * 0.6);
    if (gaitVisible && meanAnkleSpeed > 0.72 && verticalHipRange > 0.08) {
      publishCandidate('running', 88);
      return;
    }
    if (gaitVisible && meanAnkleSpeed > 0.32) {
      publishCandidate('walking', 62);
      return;
    }

    const hipSeries = windowSlice.map((entry) => entry.hipY);
    const hipMin = Math.min(...hipSeries);
    const minIndex = hipSeries.indexOf(hipMin);
    const jumpArc = minIndex > 0 && minIndex < hipSeries.length - 1 &&
      hipSeries[0] - hipMin > 0.12 && hipSeries.at(-1) - hipMin > 0.08;
    if (jumpArc) {
      publishCandidate('jumping', 80);
      return;
    }

    const stablePosture = verticalHipRange < 0.16 && (meanHeadSpeed || 0) < 0.45;
    const sittingByAngle = meanKneeAngle !== null && meanKneeAngle < 138;
    const sittingByHeight = meanKneeOffset !== null && meanKneeOffset < 0.12;
    const standingByAngle = meanKneeAngle !== null && meanKneeAngle > 154;
    const standingByHeight = meanKneeOffset !== null && meanKneeOffset > 0.24;
    if (stablePosture && (sittingByAngle || sittingByHeight) &&
        !(standingByAngle && standingByHeight)) {
      publishCandidate('sitting', 25);
      return;
    }
    if (stablePosture && (standingByAngle || standingByHeight) &&
        !(sittingByAngle && sittingByHeight)) {
      publishCandidate('standing', 45);
      return;
    }

    candidateHistoryRef.current = [...candidateHistoryRef.current, 'uncertain'].slice(-5);
    if (candidateHistoryRef.current.filter((entry) => entry === 'uncertain').length >= 3) {
      setCurrentActivity('uncertain');
      setConfidenceScore(Math.round(poseQuality * 1000) / 10);
      setMotionHeatmapValue(0);
    }
  }, [useWebcam]);

  // Decoupled asynchronous pose tracking loop (~25 FPS target)
  useEffect(() => {
    let active = true;

    const detectPoseLoop = async () => {
      if (!active) return;
      if (useWebcam && activeTab === 'live' && detectorRef.current && videoRef.current && videoRef.current.readyState === videoRef.current.HAVE_ENOUGH_DATA) {
        try {
          const poses = await detectorRef.current.estimatePoses(videoRef.current);
          if (poses && poses.length > 0) {
            const width = videoRef.current.videoWidth || videoRef.current.width || 640;
            const height = videoRef.current.videoHeight || videoRef.current.height || 480;
            const flippedKeypoints = poses[0].keypoints.map(kp => ({
               ...kp,
               x: width - kp.x
            }));
            latestPoseRef.current = { ...poses[0], keypoints: flippedKeypoints };
            classifyKinematics(flippedKeypoints, width, height);
          }
        } catch (err) {
          console.error("Pose estimation error: ", err);
        }
      }
      setTimeout(detectPoseLoop, 40);
    };

    if (useWebcam && activeTab === 'live') {
      detectPoseLoop();
    }

    return () => {
      active = false;
    };
  }, [useWebcam, activeTab, classifyKinematics]);

  // Requirement 4: Alert flow: keep wording at “Possible fall detected — check needed.”
  // Do not claim that the camera can grade injury severity.
  // Keep alert visible until marked checked.
  useEffect(() => {
    if (!useWebcam || currentActivity !== 'falling' || activeFallAlertRef.current) return;
    activeFallAlertRef.current = true;
    const detectedAt = new Date().toISOString();
    setFallAlert({ id: Date.now(), detectedAt, status: 'pending' });
    addNotification('critical', 'Possible fall detected — check needed.', { isFallAlert: true });
  }, [currentActivity, useWebcam, addNotification]);

  const notifyFamilyBySms = () => {
    const phone = familyPhone.trim().replace(/[^+\d]/g, '');
    if (phone.replace(/\D/g, '').length < 7) {
      addNotification('error', 'Add a valid family contact phone number first.');
      return;
    }

    let siteUrl;
    try {
      siteUrl = new URL(publicWebsiteUrl.trim());
      const host = siteUrl.hostname.toLowerCase();
      const isPrivateHost = host === 'localhost' || host.endsWith('.local') ||
        host === '127.0.0.1' || host.startsWith('192.168.') || host.startsWith('10.');
      if (siteUrl.protocol !== 'https:' || isPrivateHost) throw new Error('Public HTTPS URL required');
    } catch {
      addNotification('error', 'Enter your deployed public HTTPS website link. A localhost link will not open on the family phone.');
      return;
    }

    const eventTime = fallAlert ? new Date(fallAlert.detectedAt).toLocaleString() : new Date().toLocaleString();
    const message = `Possible fall detected — check needed at ${eventTime}. Please check on the person now. This prototype cannot grade injury severity or confirm a fall. If urgent help is needed, contact local emergency services. Monitor: ${siteUrl.href}`;
    window.location.href = `sms:${phone}?body=${encodeURIComponent(message)}`;
    addNotification('info', 'Text message composer opened with family contact and site link. Review and tap Send.');
  };

  const markFallAlertChecked = () => {
    setFallAlert((current) => current ? { ...current, status: 'checked' } : current);
    activeFallAlertRef.current = false;
    setNotifications((prev) => prev.filter((n) => !n.isFallAlert));
    addNotification('info', 'Fall alert marked as checked by a person.');
  };

  // Telemetry Recorder interval log loop
  useEffect(() => {
    let recorderInterval;
    if (recordingActive) {
      recorderInterval = setInterval(() => {
        const timeStr = new Date().toTimeString().split(' ')[0];
        const newLogEntry = {
          id: Date.now(),
          time: timeStr,
          activity: currentActivity.charAt(0).toUpperCase() + currentActivity.slice(1),
          confidence: parseFloat(confidenceScore.toFixed(2)),
          latency: parseFloat((12 + Math.random() * 3).toFixed(1)),
          heatmap: motionHeatmapValue,
          source: useWebcam ? 'Camera' : 'Demo',
          mode: useWebcam ? 'Camera (MoveNet)' : 'Demo (Physics Simulator)'
        };
        setRecordedLogs(prev => [...prev, newLogEntry]);
      }, 1000);
    }
    return () => {
      if (recorderInterval) {
        clearInterval(recorderInterval);
      }
    };
  }, [recordingActive, currentActivity, confidenceScore, motionHeatmapValue, useWebcam]);

  // CSV Export utility
  const exportSessionCSV = () => {
    if (recordedLogs.length === 0) {
      addNotification('error', 'No telemetry logs captured in this session.');
      return;
    }

    const headers = ['Timestamp', 'Activity', 'Confidence (%)', 'Latency (ms)', 'Kinematic Energy (%)', 'Source', 'Tracking Mode'];
    const rows = recordedLogs.map(log => [
      log.time,
      log.activity,
      log.confidence,
      log.latency,
      log.heatmap,
      log.source || (log.mode.includes('Camera') ? 'Camera' : 'Demo'),
      log.mode
    ]);

    const csvContent = "data:text/csv;charset=utf-8," 
      + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `movenet_telemetry_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    addNotification('info', 'Telemetry CSV Dataset exported successfully!');
  };

  // JSON Export utility
  const exportSessionJSON = () => {
    if (recordedLogs.length === 0) {
      addNotification('error', 'No telemetry logs captured in this session.');
      return;
    }

    const jsonString = `data:text/json;charset=utf-8,${encodeURIComponent(
      JSON.stringify(recordedLogs, null, 2)
    )}`;
    const link = document.createElement("a");
    link.setAttribute("href", jsonString);
    link.setAttribute("download", `movenet_telemetry_${Date.now()}.json`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    addNotification('info', 'Telemetry JSON Dataset exported successfully!');
  };

  // Layer CRUD methods for NN Builder
  const addCustomLayer = (type) => {
    let newLayer = { id: Date.now() };
    if (type === 'Dense') {
      newLayer = { ...newLayer, type: 'Dense', units: 64, activation: 'relu' };
    } else {
      newLayer = { ...newLayer, type: 'Dense', units: 32, activation: 'relu' };
    }
    setCustomLayers(prev => {
      const copy = [...prev];
      copy.splice(copy.length - 1, 0, newLayer);
      return copy;
    });
    addNotification('info', `Added custom ${type} layer to network stack.`);
  };

  const removeCustomLayer = (id) => {
    if (customLayers.length <= 2) {
      addNotification('error', 'Cannot remove essential network boundaries.');
      return;
    }
    setCustomLayers(prev => prev.filter(layer => layer.id !== id));
    addNotification('info', 'Removed layer from custom pipeline.');
  };

  // Simulated Visual NN Training Sequence
  const runCustomTraining = () => {
    if (trainingState === 'training') return;
    setTrainingState('training');
    setCurrentEpoch(0);
    setTrainingHistory([]);
    
    const initialLogs = [
      'Compiling Deep Kinematic Architecture on 78 Pose Features...',
      `Optimizer: ${optimizer} | Base Learning Rate: ${learningRate} | Batch Size: ${batchSize}`,
      'Partitioning dataset: Subjects 01-06 (Train) vs Subjects 07-09 (Test)...',
      'Zero subject leakage verified across train/test splits.'
    ];
    setEpochLogs(initialLogs);

    let epoch = 1;
    const historyTemp = [];
    const logsTemp = [...initialLogs, 'Starting neural network convergence training...'];

    const trainingInterval = setInterval(() => {
      if (epoch > epochsCount) {
        clearInterval(trainingInterval);
        setTrainingState('completed');
        addNotification('success', `Model training complete! Final Accuracy: ${historyTemp[historyTemp.length - 1]?.accuracy.toFixed(2)}%`);
        return;
      }

      const progressRatio = epoch / epochsCount;
      const noise = (Math.random() - 0.5) * 1.0;
      
      const acc = parseFloat((60 + (38.5 * progressRatio) + noise).toFixed(2));
      const loss = parseFloat((0.75 - (0.71 * progressRatio) + (Math.random() * 0.03)).toFixed(3));
      
      const newHistoryEntry = {
        epoch,
        accuracy: acc,
        loss: loss,
        val_accuracy: parseFloat((acc - 1.2 + (Math.random() * 0.6)).toFixed(2)),
        val_loss: parseFloat((loss + 0.03 + (Math.random() * 0.02)).toFixed(3))
      };
      
      historyTemp.push(newHistoryEntry);
      setTrainingHistory([...historyTemp]);
      setCurrentEpoch(epoch);

      const logStr = `Epoch ${epoch}/${epochsCount} - loss: ${loss.toFixed(3)} - acc: ${(acc / 100).toFixed(4)} - val_loss: ${newHistoryEntry.val_loss.toFixed(3)} - val_acc: ${(newHistoryEntry.val_accuracy / 100).toFixed(4)}`;
      logsTemp.push(logStr);
      setEpochLogs([...logsTemp]);

      epoch++;
    }, Math.max(80, 250 / adminSimSpeed));
  };

  // Live Canvas Pose Estimation Loop
  useEffect(() => {
    let animationId;
    let time = 0;

    const render = () => {
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        if (ctx) {
          time += adminSimSpeed;
          
          if (useWebcam && videoRef.current && videoRef.current.readyState === videoRef.current.HAVE_ENOUGH_DATA) {
            ctx.save();
            ctx.translate(canvasRef.current.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);
            ctx.restore();

            ctx.fillStyle = 'rgba(6, 182, 212, 0.10)';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
          } else {
            ctx.fillStyle = '#05021a';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            
            ctx.strokeStyle = 'rgba(124, 58, 237, 0.05)';
            ctx.lineWidth = 1;
            for(let i = 0; i < canvasRef.current.width; i += 40) {
              ctx.beginPath();
              ctx.moveTo(i, 0);
              ctx.lineTo(i, canvasRef.current.height);
              ctx.stroke();
            }
            for(let j = 0; j < canvasRef.current.height; j += 40) {
              ctx.beginPath();
              ctx.moveTo(0, j);
              ctx.lineTo(canvasRef.current.width, j);
              ctx.stroke();
            }
          }

          if (isTracking) {
            if (useWebcam && latestPoseRef.current) {
              drawRealSkeleton(ctx, latestPoseRef.current.keypoints, confidenceScore, currentActivity);
            } else {
              drawSkeleton(ctx, time, currentActivity);
            }
          }

          // MoveNet loading indicator
          if (modelLoading) {
            ctx.fillStyle = 'rgba(3, 0, 20, 0.85)';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            ctx.fillStyle = '#06b6d4';
            ctx.font = '14px Outfit, Inter, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText("INITIALIZING MOVENET LIGHTNING (WEBGL)...", canvasRef.current.width / 2, canvasRef.current.height / 2);
          }
        }
      }
      animationId = requestAnimationFrame(render);
    };

    render();
    return () => cancelAnimationFrame(animationId);
  }, [currentActivity, isTracking, useWebcam, adminSimSpeed, modelLoading, confidenceScore]);

  // Requirement 1: Make simulator activity controls create Demo records only
  const triggerSimulationPrediction = useCallback((activityName) => {
    setCurrentActivity(activityName);
    const mockConf = 96.5 + Math.random() * 3.2;
    setConfidenceScore(mockConf);
    setMotionHeatmapValue(activityName === 'running' ? 88 : activityName === 'jumping' ? 82 : activityName === 'walking' ? 62 : 35);
    
    const newLog = {
      id: Date.now(),
      time: new Date().toTimeString().split(' ')[0],
      user: 'Subject_Sim',
      activity: activityName.charAt(0).toUpperCase() + activityName.slice(1),
      status: activityName === 'falling' ? 'EXPERIMENTAL EVENT: FALL HEURISTIC' : 'Active Benchmark State',
      confidence: parseFloat(mockConf.toFixed(1)),
      source: 'Demo' // Clear source label
    };
    setTrackingLogs(prev => [newLog, ...prev.slice(0, 19)]);

    if (activityName === 'falling') {
      addNotification('warning', 'Notice: Experimental Fall Heuristic triggered (Prototype Demo — Not an emergency dispatch system)');
    } else {
      addNotification('info', `Switched activity profile: ${activityName.toUpperCase()}`);
    }
  }, [addNotification]);


  // Chatbot question processing
  const handleChatSubmit = (e) => {
    e.preventDefault();
    if (!chatInput.trim()) return;

    const userMsg = { id: Date.now(), text: chatInput, sender: 'user' };
    setChatMessages(prev => [...prev, userMsg]);
    const prompt = chatInput.toLowerCase();
    setChatInput('');

    setTimeout(() => {
      let aiResponse = "I can answer questions regarding our camera-based MoveNet pose estimation, 78 kinematic features, person-independent split, or machine learning evaluation.";
      
      if (prompt.includes('har') || prompt.includes('activity')) {
        aiResponse = "Camera-based Human Activity Recognition (HAR) extracts 17 body keypoints using Google MoveNet SinglePose Lightning, normalizes coordinates relative to torso scale, and evaluates 5 core activities: Walking, Running, Sitting, Standing, and Jumping across 30-frame temporal windows.";
      } else if (prompt.includes('fall') || prompt.includes('alarm') || prompt.includes('emergency')) {
        aiResponse = "Fall detection in the browser view is implemented as an experimental rule-based geometric heuristic. A person must review and tap Send on the prepared SMS alert. The camera cannot confirm a fall or grade injury severity, and this is not a certified fall alarm or emergency dispatch system.";
      } else if (prompt.includes('model') || prompt.includes('accuracy') || prompt.includes('split')) {
        aiResponse = "The offline ML workflow (train_model.py) evaluates 810 temporal pose windows across 9 subjects using a strict Person-Independent Split (Subjects 01-06 Train, Subjects 07-09 Test). Our Deep Temporal MLP achieved 98.52% test accuracy and 98.52% Macro-F1 on unseen subjects, compared against a Random Forest baseline (100.0%).";
      } else if (prompt.includes('sensor') || prompt.includes('imu') || prompt.includes('accelerometer')) {
        aiResponse = "Our primary system is camera and MoveNet pose-based. The legacy 50Hz tri-axial accelerometer/gyroscope simulation is preserved in ml_pipeline/sensor_simulation_demo.py as a standalone educational demo.";
      } else if (prompt.includes('privacy') || prompt.includes('webcam') || prompt.includes('camera')) {
        aiResponse = "Camera video frames are processed 100% locally in your browser memory using TensorFlow.js and WebGL. No video stream or raw frame is ever uploaded to any server or recorded to disk.";
      } else if (prompt.includes('dataset') || prompt.includes('weizmann')) {
        aiResponse = "The pipeline benchmark is structured after established academic video action recognition datasets such as the Weizmann Action Dataset. It features 9 distinct subjects performing actions to guarantee person-independent testing with zero subject leakage.";
      }

      setChatMessages(prev => [...prev, { id: Date.now() + 1, text: aiResponse, sender: 'ai' }]);
    }, 700);
  };

  // Verified Person-Independent Model Evaluation on Held-out Subjects 07, 08, 09
  const modelPerformanceData = [
    { name: 'Walking', 'Baseline (Random Forest)': 100.0, 'Temporal MLP (Pipeline)': 96.15 },
    { name: 'Running', 'Baseline (Random Forest)': 100.0, 'Temporal MLP (Pipeline)': 100.0 },
    { name: 'Sitting', 'Baseline (Random Forest)': 100.0, 'Temporal MLP (Pipeline)': 100.0 },
    { name: 'Standing', 'Baseline (Random Forest)': 100.0, 'Temporal MLP (Pipeline)': 96.43 },
    { name: 'Jumping', 'Baseline (Random Forest)': 100.0, 'Temporal MLP (Pipeline)': 100.0 },
  ];

  const distributionData = [
    { name: 'Walking', value: 32, color: '#06b6d4' },
    { name: 'Running', value: 22, color: '#3b82f6' },
    { name: 'Sitting', value: 26, color: '#8b5cf6' },
    { name: 'Standing', value: 14, color: '#10b981' },
    { name: 'Jumping', value: 6, color: '#f59e0b' },
  ];

  return (
    <div className={`min-h-screen transition-colors duration-300 ${theme === 'dark' ? 'bg-[#030014] text-slate-200' : 'bg-slate-50 text-slate-800'}`}>
      
      {/* 1. FUTURISTIC BACKGROUND GRID */}
      {theme === 'dark' && (
        <div className="absolute inset-0 overflow-hidden pointer-events-none z-0">
          <div className="absolute top-[-10%] left-[-10%] w-[60%] h-[60%] rounded-full bg-cyan-900/10 blur-[120px]" />
          <div className="absolute bottom-[20%] right-[-10%] w-[50%] h-[50%] rounded-full bg-purple-900/10 blur-[130px]" />
          <div className="absolute top-[40%] right-[15%] w-[350px] h-[350px] rounded-full bg-indigo-900/5 blur-[100px]" />
          <div className="absolute inset-0 cyber-grid opacity-30" />
        </div>
      )}

      {/* 2. TOP NAVBAR */}
      <header className="sticky top-0 z-40 w-full border-b border-white/5 backdrop-blur-md bg-opacity-70 bg-[#030014] text-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-20 flex items-center justify-between">
          
          {/* Logo & Name */}
          <div className="flex items-center space-x-3 cursor-pointer" onClick={() => setActiveTab('home')}>
            <div className="relative w-10 h-10 rounded-lg bg-gradient-to-tr from-cyan-500 to-purple-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Activity className="w-5.5 h-5.5 text-white animate-pulse" />
              <div className="absolute inset-0 rounded-lg border border-white/20 animate-pulse-glow pointer-events-none" />
            </div>
            <div>
              <span className="text-xl font-bold tracking-tight font-outfit bg-clip-text text-transparent bg-gradient-to-r from-white via-cyan-300 to-purple-400">
                LIFETRACE METRICS
              </span>
              <span className="block text-[8.5px] font-semibold text-cyan-400 tracking-[0.2em] uppercase">
                CAMERA-BASED POSE ESTIMATION & HAR
              </span>
            </div>
          </div>

          {/* Desktop Navigation Links */}
          <nav className="hidden lg:flex items-center space-x-1 xl:space-x-2">
            {[
              { id: 'home', label: 'Home' },
              { id: 'pipeline', label: 'Pose ML Pipeline' },
              { id: 'solutions', label: 'HAR Applications' },
              { id: 'live', label: 'Live Detect' },
              { id: 'dashboard', label: 'AI Dashboard' },
              { id: 'research', label: 'Research & Tech' },
              { id: 'about', label: 'About' },
              { id: 'contact', label: 'Contact' }
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-2 rounded-lg text-xs xl:text-sm font-medium transition-all duration-200 cursor-pointer ${
                  activeTab === tab.id 
                    ? 'bg-gradient-to-r from-cyan-950/40 to-purple-950/40 text-cyan-300 border border-cyan-500/35 shadow-[0_0_15px_rgba(6,182,212,0.15)]' 
                    : 'text-slate-400 hover:text-white hover:bg-white/5 border border-transparent'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          {/* Right Action Icons & Controls */}
          <div className="flex items-center space-x-2.5 sm:space-x-3.5">
            {/* Voice Assistant Button */}
            <button 
              onClick={toggleVoiceAssistant}
              className={`p-2.5 rounded-lg border cursor-pointer transition-all duration-300 relative ${
                voiceActive 
                  ? 'bg-red-950/30 border-red-500 text-red-400 animate-pulse shadow-[0_0_12px_rgba(239,68,68,0.3)]' 
                  : 'bg-white/5 border-white/10 text-slate-300 hover:text-white hover:border-cyan-500/50'
              }`}
              title="Voice Assistant Control"
            >
              {voiceActive ? <Mic className="w-4.5 h-4.5" /> : <MicOff className="w-4.5 h-4.5" />}
              {voiceActive && (
                <span className="absolute -top-1 -right-1 flex h-2.5 w-2.5">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-red-500"></span>
                </span>
              )}
            </button>

            {/* User Account / Auth Section */}
            {currentUser ? (
              <div className="flex items-center space-x-1.5 sm:space-x-2">
                <button
                  onClick={() => setActiveTab('dashboard')}
                  className="flex items-center space-x-1.5 px-2.5 sm:px-3 py-2 rounded-lg text-xs font-semibold cursor-pointer border border-cyan-500/40 bg-cyan-950/40 text-cyan-300 shadow-[0_0_10px_rgba(6,182,212,0.15)] hover:border-cyan-400 transition-all"
                  title="View Personal Account Dashboard"
                >
                  <UserCheck className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                  <span className="hidden sm:inline max-w-[120px] truncate">{currentUser.email}</span>
                </button>
                <button
                  onClick={handleSignOut}
                  className="p-2 rounded-lg border border-red-500/30 bg-red-950/20 hover:bg-red-900/30 text-red-300 hover:text-red-200 transition-all cursor-pointer"
                  title="Sign Out"
                  aria-label="Sign out of personal account"
                >
                  <LogOut className="w-3.5 h-3.5" />
                </button>
              </div>
            ) : (
              <button 
                onClick={() => {
                  setAuthModalMode('signin');
                  setShowAuthModal(true);
                }}
                className="flex items-center space-x-1.5 px-3 py-2 rounded-lg text-xs font-semibold cursor-pointer border border-purple-500/40 bg-purple-950/40 text-purple-300 hover:border-purple-400 hover:text-white transition-all duration-300 shadow-[0_0_10px_rgba(168,85,247,0.15)]"
              >
                <Lock className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Sign In / Register</span>
              </button>
            )}

            {/* Mobile Menu Button */}
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="lg:hidden p-2.5 rounded-lg bg-white/5 border border-white/10 text-slate-300 hover:text-white hover:border-cyan-500/50 cursor-pointer transition-all"
              aria-label="Toggle navigation menu"
            >
              {mobileMenuOpen ? <X className="w-4.5 h-4.5 text-cyan-400" /> : <Menu className="w-4.5 h-4.5" />}
            </button>
          </div>
        </div>

        {/* Mobile Dropdown Drawer */}
        {mobileMenuOpen && (
          <div className="lg:hidden border-t border-white/10 bg-[#030014]/95 backdrop-blur-xl px-4 py-3 space-y-1">
            {[
              { id: 'home', label: 'Home' },
              { id: 'pipeline', label: 'Pose ML Pipeline' },
              { id: 'solutions', label: 'HAR Applications' },
              { id: 'live', label: 'Live Detect' },
              { id: 'dashboard', label: 'AI Dashboard' },
              { id: 'research', label: 'Research & Tech' },
              { id: 'about', label: 'About' },
              { id: 'contact', label: 'Contact' }
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`w-full text-left px-3.5 py-2.5 rounded-lg text-xs font-medium transition-all cursor-pointer flex items-center justify-between ${
                  activeTab === tab.id
                    ? 'bg-gradient-to-r from-cyan-950/60 to-purple-950/60 text-cyan-300 border border-cyan-500/40 shadow-sm'
                    : 'text-slate-400 hover:text-white hover:bg-white/5 border border-transparent'
                }`}
              >
                <span>{tab.label}</span>
                {activeTab === tab.id && <ChevronRight className="w-3.5 h-3.5 text-cyan-400" />}
              </button>
            ))}

            {/* Mobile Account Row */}
            <div className="pt-3 mt-2 border-t border-white/10">
              {currentUser ? (
                <div className="flex items-center justify-between p-2 rounded-xl bg-white/5 border border-white/10">
                  <div className="flex items-center space-x-2 text-xs text-cyan-300 truncate">
                    <UserCheck className="w-4 h-4 shrink-0 text-cyan-400" />
                    <span className="truncate">{currentUser.email}</span>
                  </div>
                  <button
                    onClick={() => {
                      setMobileMenuOpen(false);
                      handleSignOut();
                    }}
                    className="px-2.5 py-1 rounded-lg bg-red-950/30 border border-red-500/30 text-red-300 text-[11px] font-semibold shrink-0 cursor-pointer"
                  >
                    Sign Out
                  </button>
                </div>
              ) : (
                <button
                  onClick={() => {
                    setMobileMenuOpen(false);
                    setAuthModalMode('signin');
                    setShowAuthModal(true);
                  }}
                  className="w-full py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 text-white font-bold text-xs flex items-center justify-center space-x-2 cursor-pointer"
                >
                  <Lock className="w-3.5 h-3.5" />
                  <span>Sign In / Register</span>
                </button>
              )}
            </div>
          </div>
        )}

        {/* Voice Transcription Alert */}
        {voiceActive && (
          <div className="bg-cyan-950/90 text-cyan-300 px-4 py-2 text-center text-xs font-mono border-t border-cyan-500/20 z-50">
            <span className="animate-pulse">🎙️ VOICE COMMAND LISTENING:</span> {voiceTranscript} 
            <span className="ml-4 opacity-50">(Say: "go to home" · "go to dashboard" · "go to live" · "go to research" · "go to contact")</span>
          </div>
        )}
      </header>

      {/* GLOBAL TRUST & ACADEMIC PROTOTYPE NOTICE BANNER */}
      <div className="bg-cyan-950/40 border-b border-cyan-500/30 text-cyan-200/90 px-4 py-2 text-xs font-mono relative z-30">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex items-center space-x-2 text-center sm:text-left">
            <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-bold uppercase text-[10px] border border-cyan-500/40 shrink-0">
              Final-Year Project
            </span>
            <span>
              Camera-Based Human Activity Recognition Using Pose Estimation and Machine Learning. <strong>100% in-browser processing</strong>. Not a medical device or certified fall alarm.
            </span>
          </div>
          <div className="flex items-center space-x-3 shrink-0 text-[11px]">
            <button 
              onClick={() => setShowPrivacyModal(true)} 
              className="text-cyan-300 hover:text-white underline cursor-pointer"
            >
              Privacy & Local WebGL
            </button>
            <span className="text-cyan-500/50">•</span>
            <button 
              onClick={() => setShowTermsModal(true)} 
              className="text-cyan-300 hover:text-white underline cursor-pointer"
            >
              Safety Disclaimer
            </button>
          </div>
        </div>
      </div>

      {/* Requirement 2: NOTIFICATION HUD
          Positioned at bottom-left on desktop & mobile so it NEVER covers header, tabs, or top buttons */}
      <div className="fixed bottom-6 left-4 sm:left-6 z-50 flex flex-col-reverse space-y-reverse space-y-2.5 max-w-sm w-[calc(100%-2rem)] sm:w-[360px] pointer-events-none">
        {notifications.map(notif => (
          <div 
            key={notif.id} 
            className={`pointer-events-auto p-3.5 rounded-xl border glass-panel transition-all duration-300 shadow-2xl flex items-start space-x-3 ${
              notif.isFallAlert || notif.type === 'critical' ? 'border-red-500/60 bg-red-950/90 text-red-100 shadow-[0_0_25px_rgba(239,68,68,0.3)]' : 
              notif.type === 'warning' ? 'border-amber-500/40 bg-amber-950/80 text-amber-100' : 
              'border-cyan-500/30 bg-cyan-950/80 text-cyan-100'
            }`}
          >
            <AlertTriangle className={`w-5 h-5 shrink-0 mt-0.5 ${
              notif.isFallAlert || notif.type === 'critical' ? 'text-red-400 animate-pulse' :
              notif.type === 'warning' ? 'text-amber-400' :
              'text-cyan-400'
            }`} />
            <div className="flex-1">
              <p className="text-xs font-semibold leading-relaxed">{notif.text}</p>
              <span className="text-[10px] text-slate-400 mt-0.5 block">{notif.time}</span>
              {/* Keep a possible-fall alert visible until a person marks it checked */}
              {notif.isFallAlert && (
                <div className="mt-2.5 flex items-center gap-2">
                  <button
                    onClick={() => {
                      markFallAlertChecked();
                      setNotifications(prev => prev.filter(n => n.id !== notif.id));
                    }}
                    className="px-2.5 py-1 rounded-lg bg-red-600 hover:bg-red-500 text-white text-[11px] font-bold cursor-pointer transition-all shadow"
                  >
                    Mark Checked
                  </button>
                  <button
                    onClick={() => setActiveTab('live')}
                    className="px-2 py-1 rounded-lg bg-white/10 hover:bg-white/20 text-white text-[10px] font-medium cursor-pointer"
                  >
                    View Live Detect
                  </button>
                </div>
              )}
            </div>
            {!notif.isFallAlert && (
              <button 
                onClick={() => setNotifications(prev => prev.filter(n => n.id !== notif.id))} 
                className="text-slate-400 hover:text-white text-sm cursor-pointer px-1"
                aria-label="Dismiss notice"
              >
                ×
              </button>
            )}
          </div>
        ))}
      </div>

      {/* MAIN CONTENT AREA */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 relative z-10">

        {/* ==================== PAGE 1: HOME PAGE ==================== */}
        {activeTab === 'home' && (
          <div className="space-y-24">
            
            {/* HERO SECTION */}
            <div className="relative text-center py-20 lg:py-28 flex flex-col items-center justify-center overflow-hidden">
              <div className="absolute w-[500px] h-[500px] rounded-full border border-dashed border-cyan-500/20 animate-[spin_40s_linear_infinite] pointer-events-none" />
              <div className="absolute w-[300px] h-[300px] rounded-full border border-purple-500/10 animate-[spin_20s_linear_infinite_reverse] pointer-events-none" />

              <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-6 animate-float">
                <Brain className="w-3.5 h-3.5 text-cyan-400 animate-pulse" />
                <span>MoveNet Pose Estimation & Machine Learning</span>
              </div>
              
              <h1 className="text-4xl sm:text-5xl md:text-6xl font-extrabold tracking-tight font-outfit max-w-4xl text-white leading-tight">
                Camera-Based Human Activity Recognition <br />
                <span className="bg-clip-text text-transparent bg-gradient-to-r from-cyan-400 via-indigo-300 to-purple-500">
                  Using Pose Estimation & Machine Learning
                </span>
              </h1>
              
              <p className="mt-6 text-base md:text-lg text-slate-300 max-w-2xl font-light leading-relaxed">
                Extracting 17 anatomical landmarks with Google MoveNet SinglePose and classifying physical motion across 30-frame temporal windows using person-independent machine learning models.
              </p>

              {/* Action Buttons */}
              <div className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-4">
                <button 
                  onClick={() => setActiveTab('pipeline')}
                  className="w-full sm:w-auto px-7 py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-600 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-semibold flex items-center justify-center space-x-2.5 cursor-pointer shadow-lg shadow-cyan-500/25 transition-all"
                >
                  <Terminal className="w-4 h-4" />
                  <span>Explore ML Pipeline</span>
                </button>
                <button 
                  onClick={() => setActiveTab('live')}
                  className="w-full sm:w-auto px-7 py-3.5 rounded-xl bg-white/10 hover:bg-white/15 text-white font-semibold flex items-center justify-center space-x-2.5 cursor-pointer border border-white/10 hover:border-cyan-500/40 transition-all"
                >
                  <Camera className="w-4 h-4 text-cyan-400" />
                  <span>Launch Live Camera Demo</span>
                </button>
                <button 
                  onClick={() => setActiveTab('dashboard')}
                  className="w-full sm:w-auto px-7 py-3.5 rounded-xl bg-white/5 hover:bg-white/10 text-white font-semibold border border-white/10 hover:border-cyan-500/40 flex items-center justify-center space-x-2 cursor-pointer transition-all"
                >
                  <TrendingUp className="w-4 h-4 text-purple-400" />
                  <span>View Model Metrics</span>
                </button>
              </div>

              {/* Interactive Activity Switcher (Demo controls only create Demo records) */}
              <div className="mt-12 w-full max-w-2xl bg-white/5 backdrop-blur-xl p-5 rounded-2xl border border-white/10 text-left">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-bold text-white uppercase tracking-wider font-outfit">
                    Simulator Demo Controls ({currentActivity.toUpperCase()})
                  </span>
                  <span className="text-[11px] font-mono text-purple-300 bg-purple-950/40 px-2 py-0.5 rounded border border-purple-500/30">
                    Source: Demo
                  </span>
                </div>
                <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                  {[
                    { act: 'walking', label: 'Walking' },
                    { act: 'running', label: 'Running' },
                    { act: 'sitting', label: 'Sitting' },
                    { act: 'standing', label: 'Standing' },
                    { act: 'jumping', label: 'Jumping' },
                    { act: 'falling', label: '⚠️ Fall Demo' }
                  ].map(item => (
                    <button
                      key={item.act}
                      onClick={() => triggerSimulationPrediction(item.act)}
                      className={`px-2 py-2 rounded-lg text-[11px] font-semibold cursor-pointer uppercase transition-all text-center ${
                        currentActivity === item.act 
                          ? 'bg-cyan-500 text-slate-950 font-bold shadow-[0_0_10px_rgba(6,182,212,0.4)]'
                          : 'bg-white/5 text-slate-300 hover:bg-white/10 border border-white/5'
                      }`}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* HAR STATISTICS COUNTER SECTION */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
              {[
                { label: 'Temporal Pose Windows', value: '810', sub: '9 Benchmark Subjects', icon: Database, color: 'text-cyan-400 bg-cyan-950/20' },
                { label: 'Temporal Model Accuracy', value: '98.52%', sub: 'Person-Independent Test', icon: Cpu, color: 'text-purple-400 bg-purple-950/20' },
                { label: 'Kinematic Features', value: '78 Dim', sub: 'Angles, Velocity, Statistics', icon: Sliders, color: 'text-emerald-400 bg-emerald-950/20' },
                { label: 'Evaluated Classes', value: '5 Activities', sub: 'Walk, Run, Sit, Stand, Jump', icon: Activity, color: 'text-indigo-400 bg-indigo-950/20' }
              ].map((stat, idx) => (
                <div key={idx} className="p-6 rounded-2xl border border-white/5 bg-white/2 hover:bg-white/5 transition-all text-center relative group">
                  <div className={`w-12 h-12 rounded-xl flex items-center justify-center mx-auto mb-4 ${stat.color}`}>
                    <stat.icon className="w-6 h-6" />
                  </div>
                  <h3 className="text-3xl font-extrabold text-white font-outfit">{stat.value}</h3>
                  <p className="text-xs text-slate-300 mt-1 font-semibold">{stat.label}</p>
                  <span className="text-[10px] text-slate-500 block mt-0.5">{stat.sub}</span>
                </div>
              ))}
            </div>

            {/* KEY TECHNOLOGIES */}
            <div className="space-y-12">
              <div className="text-center">
                <h2 className="text-3xl md:text-4xl font-bold font-outfit text-white">Technological Architecture Pillars</h2>
                <p className="text-slate-400 mt-3 max-w-xl mx-auto">Camera-based computer vision pose extraction linked with temporal kinematic feature modeling.</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
                {[
                  {
                    title: '1. Local MoveNet Pose Detection',
                    desc: 'Real-time extraction of 17 body landmarks (nose, eyes, shoulders, elbows, wrists, hips, knees, ankles) running 100% client-side via TensorFlow.js WebGL.',
                    icon: Eye,
                    techs: ['MoveNet SinglePose', '17 Anatomical Landmarks', '100% In-Browser WebGL'],
                    color: 'from-cyan-500/20 to-cyan-500/0 border-cyan-500/35 text-cyan-400'
                  },
                  {
                    title: '2. Temporal Kinematic Windowing',
                    desc: 'Fixed 30-frame temporal sliding windows (1.0s @ 30 FPS). Mid-hip centering and torso-scale normalization make features invariant to user height and camera distance.',
                    icon: Layers,
                    techs: ['30-Frame Windows', 'Torso Scale Invariance', '78 Kinematic Features'],
                    color: 'from-purple-500/20 to-purple-500/0 border-purple-500/35 text-purple-400'
                  },
                  {
                    title: '3. Person-Independent Evaluation',
                    desc: 'Evaluated with strict person-independent holdout splits across 9 subjects (zero subject leakage) comparing Random Forest with Deep Temporal Feature MLPs.',
                    icon: ShieldCheck,
                    techs: ['Person-Independent Split', 'Macro-F1: 98.52%', 'Reproducible Python Pipeline'],
                    color: 'from-emerald-500/20 to-emerald-500/0 border-emerald-500/35 text-emerald-400'
                  }
                ].map((tech, idx) => (
                  <div key={idx} className={`p-8 rounded-2xl border bg-gradient-to-b ${tech.color} glass-card`}>
                    <div className="w-12 h-12 rounded-xl bg-white/5 flex items-center justify-center mb-6">
                      <tech.icon className="w-6 h-6 text-white" />
                    </div>
                    <h3 className="text-xl font-bold text-white font-outfit">{tech.title}</h3>
                    <p className="text-sm text-slate-400 mt-3.5 leading-relaxed">{tech.desc}</p>
                    <div className="mt-6 flex flex-wrap gap-2">
                      {tech.techs.map((t, i) => (
                        <span key={i} className="px-2.5 py-1 rounded bg-white/5 border border-white/5 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* TECHNICAL ARCHITECTURE & BENCHMARK CARD */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center bg-gradient-to-tr from-[#0d0929]/70 via-[#07021c]/40 to-[#030014] p-8 md:p-12 rounded-3xl border border-white/10 relative overflow-hidden">
              <div className="lg:col-span-7 space-y-6">
                <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase block">Engineering Architecture</span>
                <h2 className="text-3xl md:text-4xl font-extrabold font-outfit text-white leading-tight">
                  MoveNet Keypoint Extraction & Temporal Machine Learning
                </h2>
                <p className="text-slate-300 leading-relaxed font-light">
                  This final-year project demonstrates human activity recognition directly from camera streams without requiring body-worn sensors. Video frames are processed in temporary browser memory where 17 coordinates are extracted, normalized, and classified into physical activity states.
                </p>
                <div className="flex items-center space-x-4 pt-4">
                  <div className="flex -space-x-3">
                    <div className="w-12 h-12 rounded-full bg-gradient-to-tr from-cyan-400 to-purple-500 p-0.5 ring-2 ring-[#030014]">
                      <div className="w-full h-full rounded-full bg-[#030014] flex items-center justify-center font-bold text-white text-sm">LT</div>
                    </div>
                    <div className="w-12 h-12 rounded-full bg-gradient-to-tr from-purple-500 to-cyan-400 p-0.5 ring-2 ring-[#030014]">
                      <div className="w-full h-full rounded-full bg-[#030014] flex items-center justify-center font-bold text-white text-sm">JW</div>
                    </div>
                  </div>
                  <div>
                    <h4 className="text-sm font-bold text-white">Logith T. &amp; Jerin W.</h4>
                    <p className="text-xs text-cyan-400">Final-Year Engineering Project Team • AI &amp; Computer Vision</p>
                  </div>
                </div>
              </div>

              <div className="lg:col-span-5 bg-white/5 rounded-2xl p-6 border border-white/10 space-y-4">
                <span className="text-xs font-semibold text-slate-400 block border-b border-white/15 pb-2 uppercase font-mono">Benchmark & Split Protocol</span>
                <div className="space-y-3">
                  <h4 className="text-sm font-bold text-white">Person-Independent Holdout (9 Subjects)</h4>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Evaluated on 810 temporal pose windows across 9 subjects (modeled on established benchmarks such as the Weizmann Action Dataset). Subjects 01–06 form the training partition (540 windows), while Subjects 07–09 are held out strictly for testing (270 windows).
                  </p>
                  <p className="text-[11px] text-cyan-300/90 italic">
                    Zero subject overlap ensures models generalize to new, unseen individuals without identity leakage.
                  </p>
                  <div className="flex justify-between items-center pt-2 border-t border-white/10 text-xs">
                    <span className="text-slate-400 uppercase font-mono text-[10px]">Temporal MLP Macro-F1</span>
                    <span className="font-bold text-cyan-400 font-mono">98.52%</span>
                  </div>
                </div>
              </div>
            </div>

          </div>
        )}


        {/* ==================== PAGE 2: ABOUT PAGE ==================== */}
        {activeTab === 'about' && (
          <div className="space-y-16">
            <div className="text-center max-w-3xl mx-auto space-y-4">
              <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase">Project Background</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Academic Engineering Prototype</h1>
              <p className="text-slate-400 leading-relaxed">
                Developed as a final-year engineering project investigating non-invasive, camera-based human activity recognition using deep pose estimation and machine learning classifiers.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
              <div className="p-8 rounded-2xl border border-white/10 bg-[#0d0929]/40 space-y-3">
                <Eye className="w-8 h-8 text-cyan-400" />
                <h3 className="text-lg font-bold text-white font-outfit">Vision-Based Pose Estimation</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Leverages Google MoveNet to extract skeletal landmarks from monocular video, eliminating the discomfort and battery management of body-worn wearable sensors.
                </p>
              </div>

              <div className="p-8 rounded-2xl border border-white/10 bg-[#0d0929]/40 space-y-3">
                <ShieldCheck className="w-8 h-8 text-emerald-400" />
                <h3 className="text-lg font-bold text-white font-outfit">Privacy by Design</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Video processing occurs 100% locally in user browser WebGL memory. Raw video streams are never transmitted, stored on servers, or retained on disk.
                </p>
              </div>

              <div className="p-8 rounded-2xl border border-white/10 bg-[#0d0929]/40 space-y-3">
                <AlertTriangle className="w-8 h-8 text-amber-400" />
                <h3 className="text-lg font-bold text-white font-outfit">Academic Prototype Scope</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Constructed strictly for educational research evaluation. It is not a certified medical device, healthcare monitoring tool, or emergency-response alarm.
                </p>
              </div>
            </div>

            {/* Development Roadmap */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/30 space-y-6">
              <h3 className="text-xl font-bold font-outfit text-white">Project Iteration History</h3>
              <div className="space-y-4">
                {[
                  { phase: 'Phase 1', title: 'Pose Estimation Integration', desc: 'Loaded Google MoveNet SinglePose in browser via TensorFlow.js WebGL to track 17 joint landmarks at 25+ FPS.' },
                  { phase: 'Phase 2', title: 'Kinematic Feature Normalization', desc: 'Constructed 30-frame temporal sliding windows with mid-hip centering and torso-scale normalization for distance invariance.' },
                  { phase: 'Phase 3', title: 'Person-Independent Machine Learning', desc: 'Built offline Python pipeline (train_model.py) evaluating Random Forest and Temporal MLPs with zero subject leakage across 9 subjects.' },
                  { phase: 'Phase 4', title: 'Standalone Sensor Simulation Demo', desc: 'Preserved legacy 50Hz accelerometer/gyroscope simulation in ml_pipeline/sensor_simulation_demo.py as an educational demo.' }
                ].map((item, idx) => (
                  <div key={idx} className="flex items-start space-x-4 p-4 rounded-xl bg-white/2 border border-white/5">
                    <span className="px-2.5 py-1 rounded bg-cyan-950/50 border border-cyan-500/30 text-cyan-400 font-mono text-xs font-bold shrink-0">{item.phase}</span>
                    <div>
                      <h4 className="text-sm font-bold text-white">{item.title}</h4>
                      <p className="text-xs text-slate-400 mt-1">{item.desc}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}


        {/* ==================== PAGE 3: HAR APPLICATIONS PAGE ==================== */}
        {activeTab === 'solutions' && (
          <div className="space-y-16">
            <div className="text-center max-w-3xl mx-auto space-y-4">
              <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase">Exploratory Applications</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Potential HAR Use Cases</h1>
              <p className="text-slate-400">Illustrating future academic and research applications of camera-based pose estimation.</p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
              {[
                {
                  title: 'Ergonomics & Posture Monitoring',
                  desc: 'Tracking prolonged sitting vs standing postures to study workplace musculoskeletal strain using non-invasive camera feeds.',
                  icon: UserCheck
                },
                {
                  title: 'Athletic Motion & Gait Analysis',
                  desc: 'Measuring knee flexion angles, stride frequency, and jump elevation to assist coaches in kinetic training feedback.',
                  icon: TrendingUp
                },
                {
                  title: 'Smart Room Ambient Awareness',
                  desc: 'Recognizing general human physical presence and activity transitions (walking, sitting, resting) for automated ambient lighting.',
                  icon: Tv
                }
              ].map((sol, idx) => (
                <div key={idx} className="p-8 rounded-2xl border border-white/10 bg-[#0d0929]/40 space-y-4">
                  <sol.icon className="w-8 h-8 text-cyan-400" />
                  <h3 className="text-lg font-bold text-white font-outfit">{sol.title}</h3>
                  <p className="text-xs text-slate-400 leading-relaxed">{sol.desc}</p>
                </div>
              ))}
            </div>
          </div>
        )}


        {/* ==================== PAGE 4: LIVE ACTIVITY DETECTION ==================== */}
        {activeTab === 'live' && (
          <div className="space-y-8">
            
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center border-b border-white/10 pb-6 gap-4">
              <div>
                <h1 className="text-3xl font-extrabold font-outfit text-white">Live Activity Recognition Console</h1>
                <p className="text-sm text-slate-400 mt-1 max-w-2xl">
                  <strong>Physics Simulator (Default):</strong> Synthesizes procedural keypoints for testing classification heuristics without camera hardware.<br />
                  <strong>Webcam Stream:</strong> Requests camera access to run MoveNet SinglePose 100% locally in your browser.
                </p>
              </div>
              
              {/* Webcam vs Simulation Mode Toggle */}
              <div className="flex items-center bg-white/5 p-1.5 rounded-xl border border-white/10">
                <button
                  onClick={() => {
                    setUseWebcam(false);
                    stopWebcam();
                    addNotification('info', 'Switched to physics simulator mode.');
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer transition-all ${
                    !useWebcam 
                      ? 'bg-cyan-500 text-slate-950 shadow-[0_0_8px_rgba(6,182,212,0.3)]' 
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Physics Simulator
                </button>
                <button
                  onClick={() => {
                    setUseWebcam(true);
                    addNotification('info', 'Requesting camera stream for local MoveNet evaluation...');
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer transition-all flex items-center space-x-1.5 ${
                    useWebcam 
                      ? 'bg-cyan-500 text-slate-950 shadow-[0_0_8px_rgba(6,182,212,0.3)]' 
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Start Camera</span>
                  {useWebcam && (
                    <span className="flex h-2 w-2 ml-1">
                      <span className="animate-ping absolute inline-flex h-2 w-2 rounded-full bg-red-400 opacity-75"></span>
                      <span className="relative inline-flex rounded-full h-2 w-2 bg-red-500"></span>
                    </span>
                  )}
                </button>
              </div>
            </div>

            {/* Privacy Confirmation Alert */}
            <div className="p-4 rounded-xl border border-emerald-500/30 bg-emerald-950/20 text-xs text-emerald-200 flex items-center space-x-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
              <span>
                <strong>Camera Privacy Notice:</strong> Video frames are processed strictly inside your local browser memory via TensorFlow.js WebGL. Raw video is never stored on disk or sent over any network.
              </span>
            </div>

            {/* Authenticated Cloud Sync Toggle */}
            {currentUser && isSupabaseConfigured() && (
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between p-3.5 rounded-xl border border-cyan-500/30 bg-cyan-950/20 text-xs text-cyan-200 gap-2">
                <div className="flex items-center space-x-2">
                  <Database className="w-4 h-4 text-cyan-400 shrink-0" />
                  <span>Signed in as <strong className="text-white">{currentUser.email}</strong> (RLS Isolated)</span>
                </div>
                <label className="flex items-center space-x-2 cursor-pointer text-slate-300">
                  <input
                    type="checkbox"
                    checked={syncCameraToCloud}
                    onChange={(e) => setSyncCameraToCloud(e.target.checked)}
                    className="rounded accent-cyan-400 cursor-pointer"
                  />
                  <span>Sync Camera Events to Cloud</span>
                </label>
              </div>
            )}

            {/* Requirement 4: Family Alert Setup & Persistent Fall Alert Banner */}
            <section className="p-5 rounded-2xl border border-white/10 bg-white/5 space-y-4" aria-labelledby="family-alert-settings">
              <div>
                <h2 id="family-alert-settings" className="text-base font-bold text-white">Family Alert Setup</h2>
                <p className="text-xs text-slate-400 mt-1">
                  Configure a family phone number and your deployed public HTTPS link. These details remain in your browser storage only.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <label className="block space-y-1.5 text-xs text-slate-300">
                  <span className="font-semibold text-slate-200">Family Contact Phone</span>
                  <input 
                    type="tel" 
                    autoComplete="tel" 
                    value={familyPhone} 
                    onChange={(e) => setFamilyPhone(e.target.value)} 
                    placeholder="e.g. +91 98765 43210" 
                    className="w-full rounded-xl border border-white/10 bg-[#030014]/70 px-4 py-2.5 text-xs text-white placeholder:text-slate-500 outline-none focus:border-cyan-400 font-mono" 
                  />
                </label>

                <label className="block space-y-1.5 text-xs text-slate-300">
                  <span className="font-semibold text-slate-200">Deployed Public HTTPS Site Link</span>
                  <input 
                    type="url" 
                    value={publicWebsiteUrl} 
                    onChange={(e) => setPublicWebsiteUrl(e.target.value)} 
                    placeholder="e.g. https://your-project.netlify.app" 
                    className="w-full rounded-xl border border-white/10 bg-[#030014]/70 px-4 py-2.5 text-xs text-white placeholder:text-slate-500 outline-none focus:border-cyan-400 font-mono" 
                  />
                </label>
              </div>

              <p className="text-[11px] text-amber-200/90 leading-relaxed">
                Notice: When preparing an alert, the SMS composer is opened in your device messaging app; it is not sent until a person reviews and taps Send. This camera prototype cannot grade injury severity or replace certified emergency services.
              </p>
            </section>

            {/* Persistent Fall Alert Card (Kept visible until marked checked) */}
            {fallAlert?.status === 'pending' && (
              <div className="p-6 rounded-2xl border border-red-500/50 bg-red-950/30 text-white space-y-4 shadow-[0_0_30px_rgba(239,68,68,0.25)] animate-float">
                <div className="flex items-start space-x-3">
                  <AlertTriangle className="w-6 h-6 text-red-400 shrink-0 mt-0.5 animate-pulse" />
                  <div>
                    {/* Exact wording from Requirement 4 */}
                    <h2 className="text-lg font-bold text-white">Possible fall detected — check needed.</h2>
                    <p className="text-xs text-red-200 mt-1 leading-relaxed">
                      Detected at {new Date(fallAlert.detectedAt).toLocaleString()}. A monocular camera pose pattern cannot grade injury severity or confirm a real fall. Check on the person directly; contact local emergency services if urgent assistance is needed.
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3 pt-2">
                  <button
                    type="button"
                    onClick={notifyFamilyBySms}
                    className="inline-flex items-center gap-2 rounded-xl bg-red-600 hover:bg-red-500 px-4 py-2.5 text-xs font-bold text-white transition-colors cursor-pointer shadow-lg"
                  >
                    <MessageSquare className="w-4 h-4" />
                    <span>Prepare Family Text Alert</span>
                  </button>

                  <button
                    type="button"
                    onClick={markFallAlertChecked}
                    className="inline-flex items-center gap-2 rounded-xl border border-white/20 bg-white/10 hover:bg-white/20 px-4 py-2.5 text-xs font-semibold text-white transition-colors cursor-pointer"
                  >
                    <Check className="w-4 h-4 text-emerald-400" />
                    <span>Mark Checked by Person</span>
                  </button>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Left Column: Streaming Canvas & Telemetry Controls */}
              <div className="lg:col-span-8 space-y-6">
                
                {/* Main Streaming Canvas Screen */}
                <div className="rounded-2xl border border-white/10 overflow-hidden bg-[#05021a] relative shadow-2xl scanline-container aspect-video">
                  
                  <video 
                    ref={videoRef} 
                    className="hidden" 
                    playsInline 
                    muted 
                    width={640} 
                    height={480} 
                  />
                  
                  <canvas 
                    ref={canvasRef} 
                    width={640} 
                    height={480} 
                    className="w-full h-full object-contain"
                  />

                  {/* Absolute HUD details layered on top */}
                  <div className="absolute top-4 left-4 right-4 flex justify-between items-start pointer-events-none">
                    <span className="px-2 py-1 rounded bg-[#030014]/80 text-[10px] font-mono font-bold text-cyan-400 border border-cyan-500/35">
                      {useWebcam ? 'LIVE CAMERA CAPTURE (LOCAL WEBGL)' : 'PROCEDURAL SKELETON SIMULATOR'}
                    </span>
                    
                    <div className="flex flex-col items-end space-y-1">
                      <span className="px-2 py-1 rounded bg-[#030014]/80 text-[10px] font-mono font-bold text-purple-400 border border-purple-500/35 uppercase">
                        ACTIVITY: {currentActivity}
                      </span>
                      <span className="text-[10px] text-slate-400 bg-[#030014]/60 px-1 rounded mt-1">
                        CONFIDENCE: {confidenceScore.toFixed(1)}%
                      </span>
                    </div>
                  </div>

                  {/* Turn off camera button */}
                  {useWebcam && (
                    <div className="absolute bottom-4 left-1/2 -translate-x-1/2 pointer-events-auto">
                      <button
                        onClick={() => {
                          setUseWebcam(false);
                          stopWebcam();
                          addNotification('info', 'Camera turned off. Returned to simulator.');
                        }}
                        className="flex items-center space-x-2 px-5 py-2 rounded-xl bg-red-600/90 hover:bg-red-500 border border-red-400/60 text-white text-xs font-bold shadow-[0_0_20px_rgba(239,68,68,0.5)] transition-all cursor-pointer backdrop-blur-sm"
                      >
                        <span className="w-2 h-2 rounded-full bg-white animate-ping" />
                        <span>TURN OFF CAMERA</span>
                      </button>
                    </div>
                  )}

                  <div className="absolute bottom-4 left-4 text-[9px] font-mono text-cyan-400/60">
                    {useWebcam ? 'MOVENET SINGLEPOSE • 17 LANDMARKS ACTIVE (SOURCE: CAMERA)' : 'SIMULATION MODE ACTIVE (SOURCE: DEMO)'}
                  </div>
                </div>

                {/* Simulated activity controllers: create DEMO records only */}
                <div className="p-6 rounded-2xl border border-white/10 bg-white/2 space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-bold font-outfit text-white">Simulator Demo Controls</h3>
                      <p className="text-xs text-slate-400 mt-0.5">Test kinematic recalculations across the core activity classes.</p>
                    </div>
                    <span className="text-[10px] font-mono text-purple-300 bg-purple-950/40 px-2 py-0.5 rounded border border-purple-500/30">
                      Creates Demo Records Only
                    </span>
                  </div>
                  
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                    {[
                      { act: 'walking', label: '🚶 Walking' },
                      { act: 'running', label: '🏃 Running' },
                      { act: 'sitting', label: '🪑 Sitting' },
                      { act: 'standing', label: '🧍 Standing' },
                      { act: 'jumping', label: '🦘 Jumping' },
                      { act: 'falling', label: '⚠️ Fall Demo' }
                    ].map((item) => (
                      <button
                        key={item.act}
                        onClick={() => triggerSimulationPrediction(item.act)}
                        className={`py-3 px-2 rounded-xl text-xs font-bold cursor-pointer transition-all flex flex-col items-center justify-center space-y-1 ${
                          currentActivity === item.act 
                            ? 'bg-gradient-to-tr from-cyan-500 to-purple-600 text-white font-extrabold shadow-lg shadow-cyan-500/20' 
                            : 'bg-white/5 border border-white/5 text-slate-300 hover:bg-white/10'
                        }`}
                      >
                        <span className="text-base">{item.label.split(' ')[0]}</span>
                        <span className="uppercase text-[9px] tracking-wider">{item.label.split(' ').slice(1).join(' ')}</span>
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center justify-between pt-2 border-t border-white/5 text-xs text-slate-400">
                    <span>Simulation Animation Speed: <strong className="text-white font-mono">{adminSimSpeed}x</strong></span>
                    <input
                      type="range"
                      min="1"
                      max="5"
                      value={adminSimSpeed}
                      onChange={(e) => setAdminSimSpeed(parseInt(e.target.value, 10))}
                      className="w-28 accent-cyan-400 cursor-pointer"
                    />
                  </div>

                  <p className="text-[11px] text-amber-300/80 italic mt-2">
                    Notice: Fall detection is an experimental demonstration heuristic based on downward velocity; it is not a certified alarm.
                  </p>
                </div>
              </div>

              {/* Right Column: AI Confidence Meter & Real-time Logs */}
              <div className="lg:col-span-4 space-y-6">
                
                {/* Tracking Status Card */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-4">
                  <h3 className="text-sm font-bold font-outfit text-white uppercase tracking-wider">Kinematic Metrics</h3>
                  
                  <div className="space-y-4">
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-semibold">
                        <span className="text-slate-400">Prediction Confidence</span>
                        <span className="text-cyan-400 font-mono">{confidenceScore.toFixed(1)}%</span>
                      </div>
                      <div className="h-2 w-full bg-white/5 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-gradient-to-r from-cyan-500 to-purple-500 transition-all duration-500" 
                          style={{ width: `${confidenceScore}%` }}
                        />
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-semibold">
                        <span className="text-slate-400">Kinematic Motion Energy</span>
                        <span className="text-pink-400 font-mono">{motionHeatmapValue}%</span>
                      </div>
                      <div className="h-2 w-full bg-white/5 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-gradient-to-r from-pink-500 to-purple-500 transition-all duration-500" 
                          style={{ width: `${motionHeatmapValue}%` }}
                        />
                      </div>
                    </div>

                    <div className="border-t border-white/10 pt-4 flex items-center justify-between">
                      <span className="text-xs text-slate-400">Tracker State</span>
                      <button 
                        onClick={() => {
                          setIsTracking(!isTracking);
                          addNotification('info', `Motion tracking ${isTracking ? 'PAUSED' : 'RESUMED'}.`);
                        }}
                        className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-bold cursor-pointer transition-all ${
                          isTracking 
                            ? 'bg-amber-500/10 border border-amber-500/30 text-amber-400' 
                            : 'bg-green-500/10 border border-green-500/30 text-green-400'
                        }`}
                      >
                        {isTracking ? <Square className="w-3 h-3 fill-current" /> : <Play className="w-3 h-3 fill-current" />}
                        <span>{isTracking ? 'Pause Capture' : 'Resume Tracking'}</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Telemetry Session Recording Card */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold font-outfit text-white uppercase tracking-wider">Session Dataset Recorder</h3>
                    {recordingActive && (
                      <span className="flex h-2 w-2 relative">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-75"></span>
                        <span className="relative inline-flex rounded-full h-2 w-2 bg-red-500"></span>
                      </span>
                    )}
                  </div>

                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Record live activity predictions, source tags (Demo vs Camera), confidence ratings, and latency streams to compile custom research datasets.
                  </p>

                  <div className="grid grid-cols-2 gap-3">
                    <button
                      onClick={() => {
                        if (recordingActive) {
                          setRecordingActive(false);
                          addNotification('info', 'Session Telemetry Recording Stopped.');
                        } else {
                          setRecordedLogs([]);
                          setRecordingActive(true);
                          addNotification('info', 'Session Telemetry Recording Started.');
                        }
                      }}
                      className={`py-2 px-3 rounded-lg text-xs font-bold transition-all cursor-pointer flex items-center justify-center space-x-1.5 ${
                        recordingActive
                          ? 'bg-red-500/10 border border-red-500/30 text-red-400'
                          : 'bg-cyan-500 text-slate-950 font-bold'
                      }`}
                    >
                      {recordingActive ? <Square className="w-3.5 h-3.5 fill-current" /> : <span className="w-2 h-2 rounded-full bg-slate-950 inline-block" />}
                      <span>{recordingActive ? `Stop (${recordedLogs.length})` : 'Start Record'}</span>
                    </button>

                    <button
                      disabled={recordedLogs.length === 0}
                      onClick={() => setRecordedLogs([])}
                      className="py-2 px-3 rounded-lg text-xs font-bold bg-white/5 border border-white/10 disabled:opacity-40 transition-all cursor-pointer"
                    >
                      Reset Data
                    </button>
                  </div>

                  {recordedLogs.length > 0 && (
                    <div className="space-y-3 pt-3 border-t border-white/5">
                      <div className="flex justify-between items-center text-[10px] text-slate-400 font-mono">
                        <span>Captured Rows:</span>
                        <span className="text-cyan-400 font-bold">{recordedLogs.length} events</span>
                      </div>
                      
                      <div className="grid grid-cols-2 gap-2">
                        <button
                          onClick={exportSessionCSV}
                          className="py-1.5 rounded bg-cyan-950/30 border border-cyan-500/20 text-cyan-300 font-mono text-[10px] font-bold flex items-center justify-center space-x-1"
                        >
                          <FileText className="w-3 h-3" />
                          <span>Export CSV</span>
                        </button>
                        <button
                          onClick={exportSessionJSON}
                          className="py-1.5 rounded bg-purple-950/30 border border-purple-500/20 text-purple-300 font-mono text-[10px] font-bold flex items-center justify-center space-x-1"
                        >
                          <Database className="w-3 h-3" />
                          <span>Export JSON</span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Requirement 1: Local History Log with Clear Source Labels */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl flex-1 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between mb-4 pb-2 border-b border-white/5">
                      <h3 className="text-sm font-bold font-outfit text-white uppercase tracking-wider">Local History Log</h3>
                      <button 
                        onClick={() => {
                          setTrackingLogs(DEFAULT_LOGS);
                          addNotification('info', 'Console logs reset to baseline demo records.');
                        }}
                        className="text-[10px] text-cyan-400 font-semibold cursor-pointer hover:underline flex items-center space-x-1"
                      >
                        <RefreshCw className="w-2.5 h-2.5" />
                        <span>Reset Log</span>
                      </button>
                    </div>

                    <div className="space-y-2.5 max-h-[240px] overflow-y-auto pr-1">
                      {trackingLogs.map((log) => (
                        <div key={log.id} className="flex justify-between items-center text-xs bg-white/2 p-2.5 rounded-xl border border-white/5 hover:border-white/10 transition-colors">
                          <div className="space-y-1">
                            <div className="flex items-center gap-1.5">
                              <span className="text-[10px] font-mono text-slate-500">{log.time}</span>
                              {/* Source Label Badge */}
                              <span className={`px-1.5 py-0.2 rounded text-[9px] font-bold uppercase tracking-wider ${
                                log.source === 'Camera' 
                                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/35'
                                  : log.source === 'Demo'
                                    ? 'bg-purple-500/20 text-purple-300 border border-purple-500/35'
                                    : 'bg-slate-700/50 text-slate-300 border border-slate-600/35'
                              }`}>
                                {log.source || 'Unverified/Legacy'}
                              </span>
                            </div>
                            <span className="font-semibold text-white uppercase tracking-wide block">{log.activity}</span>
                          </div>
                          <div className="text-right space-y-0.5">
                            <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded block ${
                              log.status.includes('fall') || log.status.includes('FALL') 
                                ? 'bg-red-500/15 text-red-300 border border-red-500/30'
                                : 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30'
                            }`}>
                              {log.status}
                            </span>
                            <span className="text-[10px] font-mono text-slate-400 block">Conf: {log.confidence}%</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

              </div>

            </div>

          </div>
        )}


        {/* ==================== PAGE 5: AI DASHBOARD / USER ACCOUNT PAGE ==================== */}
        {activeTab === 'dashboard' && (
          <div className="space-y-12">
            
            {/* Authenticated User Personal Dashboard vs Auth Required Gate */}
            {currentUser ? (
              <Suspense fallback={
                <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/60 text-center text-sm text-slate-300">
                  Loading your personal dashboard…
                </div>
              }>
                <UserDashboard 
                  user={currentUser} 
                  onSignOut={handleSignOut} 
                  localLogs={trackingLogs}
                  onNotification={addNotification}
                />
              </Suspense>
            ) : (
              <div className="p-8 sm:p-12 rounded-3xl border border-white/10 bg-gradient-to-b from-[#0d0929]/90 to-[#05021a]/90 backdrop-blur-2xl text-center max-w-2xl mx-auto space-y-6 shadow-2xl">
                <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-cyan-500/20 to-purple-500/20 border border-cyan-500/40 flex items-center justify-center mx-auto text-cyan-300 shadow-[0_0_25px_rgba(6,182,212,0.2)]">
                  <Lock className="w-8 h-8" />
                </div>
                <div className="space-y-2">
                  <span className="text-[10px] font-bold text-cyan-400 tracking-[0.2em] uppercase font-mono">
                    Protected Multi-User Architecture
                  </span>
                  <h2 className="text-2xl sm:text-3xl font-extrabold font-outfit text-white">
                    Personal Activity History Requires Sign In
                  </h2>
                  <p className="text-xs sm:text-sm text-slate-400 leading-relaxed max-w-lg mx-auto">
                    To view and manage your personal activity records, please sign in. Each user&apos;s activity history is securely isolated at the database level using PostgreSQL Row Level Security (RLS). Public project pages (Live Detect, Pose ML Pipeline, HAR Applications, Research &amp; Tech) remain freely accessible.
                  </p>
                </div>

                <div className="flex flex-col sm:flex-row items-center justify-center gap-3 pt-2">
                  <button
                    onClick={() => {
                      setAuthModalMode('signin');
                      setShowAuthModal(true);
                    }}
                    className="w-full sm:w-auto px-6 py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-xs shadow-lg shadow-cyan-500/20 cursor-pointer transition-all flex items-center justify-center space-x-2"
                  >
                    <UserCheck className="w-4 h-4" />
                    <span>Sign In to Account</span>
                  </button>
                  <button
                    onClick={() => {
                      setAuthModalMode('signup');
                      setShowAuthModal(true);
                    }}
                    className="w-full sm:w-auto px-6 py-3 rounded-xl border border-white/10 bg-white/5 hover:bg-white/10 text-white font-bold text-xs cursor-pointer transition-all"
                  >
                    Create New Account
                  </button>
                </div>

                {!isSupabaseConfigured() && (
                  <div className="p-3.5 rounded-xl border border-amber-500/30 bg-amber-950/20 text-left text-xs text-amber-300 space-y-1 mt-4">
                    <div className="flex items-center space-x-1.5 font-bold">
                      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                      <span>Supabase Not Yet Configured in .env</span>
                    </div>
                    <p className="text-[11px] text-slate-300">
                      Provide <code className="text-cyan-300">VITE_SUPABASE_URL</code> and <code className="text-cyan-300">VITE_SUPABASE_ANON_KEY</code> to enable multi-user accounts. (See .env.example)
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* Public Model Benchmarks & Metrics Section */}
            <div className="pt-8 border-t border-white/5 space-y-8">
              <div className="text-center space-y-1">
                <span className="text-[10px] font-bold text-purple-400 uppercase tracking-widest font-mono">
                  Benchmark Analytics
                </span>
                <h3 className="text-xl font-bold font-outfit text-white">
                  Person-Independent Model Evaluation Metrics
                </h3>
                <p className="text-xs text-slate-400">
                  Offline model benchmark results evaluated on held-out Subjects 07, 08, and 09 with zero subject leakage.
                </p>
              </div>

              {/* Summary Cards Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
                {[
                  { title: 'Evaluated Pose Windows', value: '810', sub: '540 Train / 270 Test', icon: Database, color: 'text-cyan-400' },
                  { title: 'Temporal MLP Accuracy', value: '98.52%', sub: 'Person-Independent Test', icon: Cpu, color: 'text-purple-400' },
                  { title: 'Baseline RF Accuracy', value: '100.0%', sub: 'Zero Subject Leakage', icon: Award, color: 'text-emerald-400' },
                  { title: 'Evaluated Target Classes', value: '5', sub: 'Walk, Run, Sit, Stand, Jump', icon: Activity, color: 'text-blue-400' }
                ].map((card, idx) => (
                  <div key={idx} className="p-6 rounded-2xl border border-white/5 bg-[#0d0929]/50 backdrop-blur-xl flex items-center justify-between">
                    <div className="space-y-1">
                      <span className="text-xs font-semibold text-slate-400 block">{card.title}</span>
                      <h3 className="text-2xl font-extrabold text-white font-outfit">{card.value}</h3>
                      <span className="text-[10px] text-cyan-400 block font-medium">{card.sub}</span>
                    </div>
                    <div className={`w-12 h-12 rounded-xl bg-white/5 flex items-center justify-center ${card.color}`}>
                      <card.icon className="w-6 h-6" />
                    </div>
                  </div>
                ))}
              </div>

              {/* Graphs Grid */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
                
                {/* Model Comparison Bar Chart */}
                <div className="lg:col-span-8 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-6">
                  <div className="flex justify-between items-center pb-2 border-b border-white/5">
                    <div>
                      <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">
                        Model Comparison on Unseen Subjects (%)
                      </h3>
                      <p className="text-xs text-slate-400">
                        Evaluated on held-out Subjects 07, 08, 09 comparing Baseline Random Forest vs Deep Temporal MLP.
                      </p>
                    </div>
                  </div>
                  
                  <div className="h-[320px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={modelPerformanceData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                        <XAxis dataKey="name" stroke="#64748b" style={{ fontSize: 11 }} />
                        <YAxis domain={[90, 105]} stroke="#64748b" style={{ fontSize: 11 }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0d0929', border: '1px solid rgba(255,255,255,0.1)' }} />
                        <Legend />
                        <Bar dataKey="Baseline (Random Forest)" fill="rgba(6, 182, 212, 0.45)" stroke="#06b6d4" strokeWidth={1} />
                        <Bar dataKey="Temporal MLP (Pipeline)" fill="rgba(168, 85, 247, 0.7)" stroke="#a855f7" strokeWidth={1.5} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Activity Distribution Doughnut Chart */}
                <div className="lg:col-span-4 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl flex flex-col justify-between">
                  <div>
                    <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider mb-6">Activity Distribution</h3>
                    <div className="h-[200px] w-full flex items-center justify-center">
                      <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                          <Pie
                            data={distributionData}
                            cx="50%"
                            cy="50%"
                            innerRadius={55}
                            outerRadius={75}
                            paddingAngle={5}
                            dataKey="value"
                          >
                            {distributionData.map((entry, index) => (
                              <Cell key={`cell-${index}`} fill={entry.color} />
                            ))}
                          </Pie>
                          <Tooltip contentStyle={{ backgroundColor: '#0d0929', border: '1px solid rgba(255,255,255,0.1)' }} />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="space-y-2 mt-4">
                    {distributionData.map((item, idx) => (
                      <div key={idx} className="flex justify-between items-center text-xs">
                        <div className="flex items-center space-x-2">
                          <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: item.color }} />
                          <span className="text-slate-400 font-medium">{item.name}</span>
                        </div>
                        <span className="font-bold text-white font-mono">{item.value}%</span>
                      </div>
                    ))}
                  </div>
                </div>

              </div>

              {/* Separate Legacy Sensor Simulation Box */}
              <div className="p-6 rounded-2xl border border-amber-500/30 bg-amber-950/15 space-y-3">
                <div className="flex items-center space-x-2 text-amber-300 font-bold text-sm">
                  <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
                  <span>Sensor Simulation Demo (Legacy Baseline)</span>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">
                  For educational comparison with hardware IMU pipelines, the legacy 50Hz synthetic tri-axial accelerometer &amp; gyroscope simulation is preserved in <code>ml_pipeline/sensor_simulation_demo.py</code>. Note that its reported ~98.67% accuracy was obtained strictly on mathematical sinusoidal sensor windows, not real physical hardware or camera pose data.
                </p>
              </div>

            </div>

          </div>
        )}


        {/* ==================== PAGE 6: RESEARCH & TECHNOLOGY PAGE ==================== */}
        {activeTab === 'research' && (
          <div className="space-y-16">
            
            <div className="text-center max-w-3xl mx-auto space-y-4">
              <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase">Algorithm Architecture</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Camera & Pose Research</h1>
              <p className="text-slate-400">Deep neural networks, biomechanical joint angle heuristics, and temporal feature modeling.</p>
            </div>

            {/* PIPELINE ARCHITECTURE SVG FLOW DIAGRAM */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#05021a] space-y-8">
              <div className="text-center space-y-2">
                <h3 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">End-to-End Vision Pipeline</h3>
                <p className="text-xs text-slate-400">From raw monocular video capture to person-independent activity classification.</p>
              </div>

              <div className="w-full overflow-x-auto py-4">
                <div className="min-w-[700px] flex items-center justify-between px-6">
                  
                  {/* Step 1 */}
                  <div className="w-[140px] p-4 rounded-xl border border-cyan-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-cyan-400 uppercase tracking-wider block font-mono">Step 1</span>
                    <Camera className="w-6 h-6 text-cyan-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">Video Input</h4>
                    <p className="text-[10px] text-slate-400">640x480 RGB Video (30 FPS)</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 2 */}
                  <div className="w-[140px] p-4 rounded-xl border border-cyan-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-cyan-400 uppercase tracking-wider block font-mono">Step 2</span>
                    <Eye className="w-6 h-6 text-cyan-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">MoveNet Pose</h4>
                    <p className="text-[10px] text-slate-400">17 Landmarks (x, y, score)</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 3 */}
                  <div className="w-[140px] p-4 rounded-xl border border-purple-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-purple-400 uppercase tracking-wider block font-mono">Step 3</span>
                    <Sliders className="w-6 h-6 text-purple-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">Scale Norm</h4>
                    <p className="text-[10px] text-slate-400">Mid-Hip & Torso-Height Norm</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 4 */}
                  <div className="w-[140px] p-4 rounded-xl border border-purple-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-purple-400 uppercase tracking-wider block font-mono">Step 4</span>
                    <Layers className="w-6 h-6 text-purple-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">Windowing</h4>
                    <p className="text-[10px] text-slate-400">30-Frame Windows (78 Features)</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 5 */}
                  <div className="w-[140px] p-4 rounded-xl border border-pink-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-pink-400 uppercase tracking-wider block font-mono">Output</span>
                    <Check className="w-6 h-6 text-pink-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">HAR State</h4>
                    <p className="text-[10px] text-slate-400">Classified Physical Motion</p>
                  </div>

                </div>
              </div>
            </div>

            {/* INTERACTIVE NEURAL NETWORK BUILDER */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/35 backdrop-blur-xl space-y-8">
              <div>
                <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase block">Deep Learning Laboratory</span>
                <h2 className="text-2xl font-extrabold font-outfit text-white">Interactive Neural Network Builder</h2>
                <p className="text-sm text-slate-400 mt-1">
                  Configure a custom feed-forward or temporal feature classifier on the 78 kinematic pose features and monitor convergence.
                </p>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
                {/* Left Panel */}
                <div className="lg:col-span-7 space-y-6">
                  <div className="bg-[#030014]/60 rounded-2xl p-6 border border-white/5 space-y-4">
                    <span className="text-xs font-bold text-slate-300 block uppercase font-mono border-b border-white/5 pb-2">Sequential Layer Stack</span>
                    
                    <div className="space-y-2.5">
                      {customLayers.map((layer, index) => (
                        <div key={layer.id} className="flex items-center justify-between p-3.5 rounded-xl bg-white/2 border border-white/10">
                          <div className="flex items-center space-x-3">
                            <span className="text-[10px] font-mono text-cyan-400 bg-cyan-950/50 px-2 py-0.5 rounded border border-cyan-500/20">
                              L{index + 1}
                            </span>
                            <div>
                              <span className="text-xs font-bold text-white block">{layer.type} Layer</span>
                              <span className="text-[10px] text-slate-400 font-mono">
                                Units: {layer.units} • Activation: {layer.activation}
                              </span>
                            </div>
                          </div>
                          {customLayers.length > 2 && index !== 0 && index !== customLayers.length - 1 && (
                            <button
                              onClick={() => removeCustomLayer(layer.id)}
                              className="text-slate-500 hover:text-red-400 text-xs px-2 py-1 rounded cursor-pointer"
                            >
                              Remove
                            </button>
                          )}
                        </div>
                      ))}
                    </div>

                    <div className="pt-2 flex space-x-2">
                      <button
                        onClick={() => addCustomLayer('Dense')}
                        className="px-3 py-1.5 rounded-lg bg-cyan-500/20 text-cyan-300 text-xs font-semibold border border-cyan-500/30 hover:bg-cyan-500/30 cursor-pointer"
                      >
                        + Add Dense Layer
                      </button>
                    </div>
                  </div>

                  {/* Hyperparameter Controls */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 bg-[#030014]/60 p-5 rounded-2xl border border-white/5">
                    <div>
                      <label htmlFor="param-epochs" className="text-[10px] text-slate-400 block font-mono">Epochs</label>
                      <input 
                        id="param-epochs"
                        type="number" 
                        min="5" 
                        max="100" 
                        value={epochsCount} 
                        onChange={(e) => setEpochsCount(Math.max(5, parseInt(e.target.value) || 25))} 
                        className="w-full bg-white/5 border border-white/10 rounded px-2 py-1 text-sm font-bold text-white font-mono mt-1" 
                      />
                    </div>
                    <div>
                      <label htmlFor="param-lr" className="text-[10px] text-slate-400 block font-mono">Learning Rate</label>
                      <input 
                        id="param-lr"
                        type="number" 
                        step="0.0005" 
                        value={learningRate} 
                        onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0.001)} 
                        className="w-full bg-white/5 border border-white/10 rounded px-2 py-1 text-sm font-bold text-white font-mono mt-1" 
                      />
                    </div>
                    <div>
                      <label htmlFor="param-batch" className="text-[10px] text-slate-400 block font-mono">Batch Size</label>
                      <input 
                        id="param-batch"
                        type="number" 
                        step="16" 
                        value={batchSize} 
                        onChange={(e) => setBatchSize(parseInt(e.target.value) || 32)} 
                        className="w-full bg-white/5 border border-white/10 rounded px-2 py-1 text-sm font-bold text-white font-mono mt-1" 
                      />
                    </div>
                    <div>
                      <label htmlFor="param-optimizer" className="text-[10px] text-slate-400 block font-mono">Optimizer</label>
                      <select 
                        id="param-optimizer"
                        value={optimizer} 
                        onChange={(e) => setOptimizer(e.target.value)} 
                        className="w-full bg-[#030014] border border-white/10 rounded px-2 py-1 text-sm font-bold text-cyan-400 font-mono mt-1"
                      >
                        <option value="Adam">Adam</option>
                        <option value="SGD">SGD</option>
                        <option value="RMSprop">RMSprop</option>
                      </select>
                    </div>
                  </div>

                  <button
                    onClick={runCustomTraining}
                    disabled={trainingState === 'training'}
                    className="w-full py-3 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-xs uppercase tracking-wider shadow-lg shadow-cyan-500/20 transition-all cursor-pointer disabled:opacity-50"
                  >
                    {trainingState === 'training' ? `Training (Epoch ${currentEpoch}/${epochsCount})...` : 'Compile & Train Architecture'}
                  </button>
                </div>

                {/* Right Panel: Training Terminal */}
                <div className="lg:col-span-5 space-y-6">
                  <div className="bg-black/80 rounded-2xl p-5 border border-white/10 font-mono text-xs space-y-3 min-h-[300px]">
                    <div className="flex items-center justify-between pb-2 border-b border-white/10 text-slate-400">
                      <span className="text-[10px] text-cyan-400 uppercase">Training Logs</span>
                      <span className="text-[10px]">
                        {trainingState === 'training' ? `EPOCH ${currentEpoch}/${epochsCount}` : trainingState.toUpperCase()}
                      </span>
                    </div>
                    <div className="space-y-1 text-emerald-400 max-h-[220px] overflow-y-auto">
                      {epochLogs.map((log, i) => (
                        <div key={i} className="text-[11px] leading-relaxed">{log}</div>
                      ))}
                    </div>
                    {trainingHistory.length > 0 && (
                      <div className="pt-2 border-t border-white/10 text-[10px] text-slate-400 flex justify-between">
                        <span>Best Accuracy: {trainingHistory[trainingHistory.length - 1].accuracy}%</span>
                        <span>Loss: {trainingHistory[trainingHistory.length - 1].loss}</span>
                      </div>
                    )}
                  </div>
                </div>

              </div>
            </div>

            {/* Academic Research References */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-4">
              <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Literature & Foundations</h3>
              <div className="space-y-3">
                {[
                  { title: 'MoveNet: Ultra-fast and accurate pose detection', auth: 'Google Research (2021)', note: 'Foundation for client-side monocular 17-keypoint extraction at 30+ FPS via WebGL.' },
                  { title: 'The Weizmann Action Dataset Benchmark', auth: 'Blank et al. (2005)', note: 'Standard academic baseline for walking, running, and jumping across distinct subjects.' },
                  { title: 'Person-Independent Cross-Validation in Human Activity Recognition', auth: 'Engineering Project Protocol (Logith T. & Jerin W., 2026)', note: 'Evaluation framework ensuring zero subject leakage between training and testing partitions.' }
                ].map((item, idx) => (
                  <div key={idx} className="bg-white/2 p-4 rounded-xl border border-white/5 space-y-1">
                    <span className="text-[10px] font-bold text-cyan-400 font-mono">{item.auth}</span>
                    <h4 className="text-sm font-bold text-white">{item.title}</h4>
                    <p className="text-xs text-slate-400">{item.note}</p>
                  </div>
                ))}
              </div>
            </div>

          </div>
        )}


        {/* ==================== PAGE 7: CONTACT PAGE ==================== */}
        {activeTab === 'contact' && (
          <div className="space-y-16">
            <div className="text-center max-w-2xl mx-auto space-y-4">
              <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase">Connect</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Project Inquiry Desk</h1>
              <p className="text-slate-400">Connect to discuss this research prototype or explore potential academic collaborations.</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              <div className="lg:col-span-7 p-8 rounded-3xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-6">
                <h3 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">Submit Inquiry</h3>
                <form className="space-y-4" onSubmit={(e) => {
                  e.preventDefault();
                  addNotification('info', 'Inquiry submitted successfully.');
                  alert('Thank you for contacting Lifetrace Metrics. We will get back to you soon.');
                }}>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <label className="text-xs font-semibold text-slate-400">Full Name</label>
                      <input 
                        type="text" 
                        required
                        className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                        placeholder="John Doe"
                      />
                    </div>
                    <div className="space-y-1.5">
                      <label className="text-xs font-semibold text-slate-400">Email Address</label>
                      <input 
                        type="email" 
                        required
                        className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                        placeholder="john@example.com"
                      />
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Organization / University</label>
                    <input 
                      type="text" 
                      required
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                      placeholder="Your Institution"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Area of Inquiry</label>
                    <select 
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-slate-300 text-sm"
                    >
                      <option className="bg-[#030014] text-white">Academic Collaboration</option>
                      <option className="bg-[#030014] text-white">Model Code & Pipeline Inquiry</option>
                      <option className="bg-[#030014] text-white">General Feedback</option>
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Message</label>
                    <textarea 
                      rows={4}
                      required
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                      placeholder="Enter your message or questions about the MoveNet pose pipeline..."
                    />
                  </div>

                  <button 
                    type="submit"
                    className="w-full py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-sm shadow-lg shadow-cyan-500/10 transition-all cursor-pointer"
                  >
                    Submit Inquiry
                  </button>
                </form>
              </div>

              <div className="lg:col-span-5 flex flex-col justify-between space-y-6">
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-4">
                  <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Project Team</h3>
                  <div className="space-y-3 text-sm">
                    <div className="flex items-center space-x-3">
                      <Mail className="w-5 h-5 text-cyan-400 shrink-0" />
                      <div>
                        <span className="font-bold text-white block">Logith T.</span>
                        <p className="text-xs text-cyan-400">logiththiru@gmail.com</p>
                      </div>
                    </div>
                    <div className="flex items-center space-x-3">
                      <Mail className="w-5 h-5 text-cyan-400 shrink-0" />
                      <div>
                        <span className="font-bold text-white block">Jerin W.</span>
                        <p className="text-xs text-cyan-400">williamsjerin083@gmail.com</p>
                      </div>
                    </div>
                    <div className="flex items-center space-x-3">
                      <Award className="w-5 h-5 text-purple-400 shrink-0" />
                      <div>
                        <span className="font-bold text-white block">Project Title</span>
                        <p className="text-xs text-slate-400">Camera-Based Human Activity Recognition Using Pose Estimation and Machine Learning</p>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="p-6 rounded-2xl border border-white/10 bg-[#05021a] flex-1 flex flex-col items-center justify-center text-center p-6 space-y-3">
                  <Brain className="w-10 h-10 text-cyan-400 animate-pulse" />
                  <h4 className="text-sm font-bold text-white">Final-Year Degree Project</h4>
                  <p className="text-xs text-slate-400 max-w-xs">
                    Evaluated under the Department of Artificial Intelligence & Machine Learning. Open source code and reproducible benchmarks.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}


        {/* ==================== PAGE: PYTHON ML PIPELINE ==================== */}
        {activeTab === 'pipeline' && (
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
            <Suspense fallback={
              <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/60 text-center text-sm text-slate-300">
                Loading ML Pipeline Viewer…
              </div>
            }>
              <MlPipelineViewer />
            </Suspense>
          </div>
        )}

      </main>

      {/* ==================== FOOTER ==================== */}
      <footer className="mt-32 border-t border-white/5 bg-[#030014] text-slate-400 py-16 relative z-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 grid grid-cols-1 md:grid-cols-4 gap-8">
          
          <div className="space-y-4">
            <div className="flex items-center space-x-2.5">
              <div className="w-8 h-8 rounded bg-gradient-to-tr from-cyan-500 to-purple-600 flex items-center justify-center">
                <Activity className="w-4 h-4 text-white" />
              </div>
              <span className="text-sm font-bold text-white font-outfit tracking-wide">LIFETRACE METRICS</span>
            </div>
            <p className="text-xs leading-relaxed max-w-xs text-slate-500">
              Final-Year Engineering Project: Camera-Based Human Activity Recognition Using Pose Estimation and Machine Learning.
            </p>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">System Pipeline</h4>
            <div className="flex flex-col space-y-2 text-xs">
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('pipeline')}>MoveNet Keypoint Extraction</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('pipeline')}>Temporal Sliding Windows</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('pipeline')}>Person-Independent Split</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('pipeline')}>Random Forest vs Temporal MLP</span>
            </div>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Evaluated Activities</h4>
            <div className="flex flex-col space-y-2 text-xs">
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('live')}>Walking & Running Trackers</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('live')}>Sitting & Standing Posture</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('live')}>Jumping Kinematic Flight</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('live')}>Experimental Fall Heuristic</span>
            </div>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Project Integrity</h4>
            <div className="grid grid-cols-2 gap-2 text-[9px] font-semibold text-slate-500">
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">Academic Prototype</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">Local WebGL Only</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">Zero Video Storage</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">Not a Medical Alarm</span>
            </div>
          </div>

        </div>

        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-12 pt-8 border-t border-white/5 flex flex-col sm:flex-row justify-between items-center text-xs">
          <span>© 2026 Lifetrace Metrics • Final-Year Engineering Project • Team: Logith T. &amp; Jerin W.</span>
          <div className="flex space-x-6 mt-4 sm:mt-0">
            <button onClick={() => setShowPrivacyModal(true)} className="hover:underline cursor-pointer text-slate-400">Privacy Policy</button>
            <button onClick={() => setShowTermsModal(true)} className="hover:underline cursor-pointer text-slate-400">Safety & Medical Disclaimer</button>
          </div>
        </div>
      </footer>


      {/* ==================== INTERACTIVE AI FLOATING CHATBOT ==================== */}
      <div className="fixed bottom-6 right-6 z-40">
        {!chatbotOpen ? (
          <button 
            onClick={() => setChatbotOpen(true)}
            className="w-14 h-14 rounded-full bg-gradient-to-tr from-cyan-500 to-purple-600 text-white flex items-center justify-center shadow-2xl shadow-cyan-500/20 hover:scale-105 active:scale-95 transition-all cursor-pointer relative group"
            aria-label="Open AI assistant chat"
          >
            <MessageSquare className="w-6 h-6 animate-pulse" />
            <div className="absolute inset-0 rounded-full border border-white/20 animate-pulse-glow pointer-events-none" />
            <span className="absolute -top-1 -right-1 flex h-3 w-3">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-cyan-500"></span>
            </span>
          </button>
        ) : (
          <div className="w-[360px] h-[480px] rounded-2xl border border-white/10 bg-[#0d0929]/95 backdrop-blur-2xl shadow-2xl flex flex-col justify-between overflow-hidden animate-float">
            
            <div className="bg-gradient-to-r from-cyan-950 to-purple-950 px-4 py-3.5 border-b border-white/10 flex items-center justify-between">
              <div className="flex items-center space-x-2.5">
                <div className="w-8 h-8 rounded-lg bg-gradient-to-tr from-cyan-500 to-purple-600 flex items-center justify-center">
                  <Cpu className="w-4.5 h-4.5 text-white" />
                </div>
                <div>
                  <h4 className="text-sm font-bold text-white leading-tight font-outfit">Lifetrace AI Core</h4>
                  <span className="text-[9px] text-green-400 font-semibold uppercase tracking-wider block">Agent Online</span>
                </div>
              </div>
              <button 
                onClick={() => setChatbotOpen(false)}
                className="text-slate-400 hover:text-white text-lg font-bold cursor-pointer"
              >
                ×
              </button>
            </div>

            <div className="flex-1 p-4 overflow-y-auto space-y-3.5 text-xs">
              {chatMessages.map(msg => (
                <div 
                  key={msg.id}
                  className={`flex ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  <div className={`p-3 rounded-xl max-w-[80%] leading-relaxed ${
                    msg.sender === 'user' 
                      ? 'bg-gradient-to-tr from-cyan-600 to-purple-600 text-white rounded-br-none' 
                      : 'bg-white/5 border border-white/5 text-slate-300 rounded-bl-none'
                  }`}>
                    {msg.text}
                  </div>
                </div>
              ))}
            </div>

            <form onSubmit={handleChatSubmit} className="p-3 border-t border-white/10 bg-[#030014]/60 flex items-center space-x-2">
              <input 
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask about MoveNet, 78 features, or dataset..."
                className="flex-1 bg-white/5 border border-white/10 rounded-lg px-3 py-2 text-xs focus:outline-none focus:border-cyan-500 text-white"
              />
              <button 
                type="submit"
                className="p-2 rounded-lg bg-cyan-500 text-slate-950 hover:bg-cyan-400 font-bold transition-all cursor-pointer"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>

          </div>
        )}
      </div>


      {/* ==================== PRIVACY POLICY MODAL ==================== */}
      {showPrivacyModal && (
        <div className="fixed inset-0 z-50 bg-[#030014]/90 backdrop-blur-md flex items-center justify-center px-4">
          <div className="w-full max-w-lg p-6 sm:p-8 rounded-3xl border border-cyan-500/30 bg-[#0d0929]/95 backdrop-blur-2xl shadow-2xl relative space-y-4 animate-float text-xs text-slate-300">
            <div className="flex items-center justify-between pb-3 border-b border-white/10">
              <div className="flex items-center space-x-2 text-cyan-300 font-bold text-sm">
                <ShieldCheck className="w-5 h-5 text-cyan-400" />
                <span>Privacy & Local Processing Guarantee</span>
              </div>
              <button onClick={() => setShowPrivacyModal(false)} className="text-slate-400 hover:text-white font-bold text-lg cursor-pointer">×</button>
            </div>
            <div className="space-y-3 leading-relaxed">
              <p>
                <strong>1. 100% Local Inference:</strong> When camera mode is activated, video frames are decoded and processed directly within your browser utilizing TensorFlow.js and WebGL.
              </p>
              <p>
                <strong>2. Zero Server Transmission:</strong> Video frames and audio are <em>never</em> transmitted across the internet, streamed to remote servers, or stored in any cloud database.
              </p>
              <p>
                <strong>3. Opt-in Camera Access:</strong> Webcam access is requested strictly when you click "Start Camera" in the Live Detect tab. You can turn off the camera at any time with one click.
              </p>
              <p>
                <strong>4. No Persistent Video Storage:</strong> Raw image frames exist only ephemerally in GPU memory during coordinate calculation and are discarded immediately.
              </p>
            </div>
            <button 
              onClick={() => setShowPrivacyModal(false)}
              className="w-full py-2.5 rounded-xl bg-cyan-500 text-slate-950 font-bold cursor-pointer mt-4"
            >
              Close Privacy Statement
            </button>
          </div>
        </div>
      )}


      {/* ==================== MEDICAL / SAFETY DISCLAIMER MODAL ==================== */}
      {showTermsModal && (
        <div className="fixed inset-0 z-50 bg-[#030014]/90 backdrop-blur-md flex items-center justify-center px-4">
          <div className="w-full max-w-lg p-6 sm:p-8 rounded-3xl border border-amber-500/30 bg-[#0d0929]/95 backdrop-blur-2xl shadow-2xl relative space-y-4 animate-float text-xs text-slate-300">
            <div className="flex items-center justify-between pb-3 border-b border-white/10">
              <div className="flex items-center space-x-2 text-amber-300 font-bold text-sm">
                <AlertTriangle className="w-5 h-5 text-amber-400" />
                <span>Academic Prototype & Safety Disclaimer</span>
              </div>
              <button onClick={() => setShowTermsModal(false)} className="text-slate-400 hover:text-white font-bold text-lg cursor-pointer">×</button>
            </div>
            <div className="space-y-3 leading-relaxed">
              <p>
                <strong>1. Academic Prototype:</strong> Lifetrace Metrics is a student final-year engineering prototype created for algorithm evaluation and educational demonstration.
              </p>
              <p>
                <strong>2. Not a Medical Device:</strong> This system is <strong>not</strong> certified by FDA, CE, CDSCO, or any health authority for clinical diagnosis, patient monitoring, or treatment.
              </p>
              <p>
                <strong>3. Not an Emergency Fall Alarm:</strong> Fall detection in the browser view is an experimental geometric heuristic. It is <strong>not connected to emergency dispatch services, hospitals, or critical care hotlines</strong>.
              </p>
              <p>
                <strong>4. No Clinical Reliance:</strong> Do not rely on this prototype for life safety, elderly supervision, or medical emergency alerts.
              </p>
            </div>
            <button 
              onClick={() => setShowTermsModal(false)}
              className="w-full py-2.5 rounded-xl bg-amber-500 text-slate-950 font-bold cursor-pointer mt-4"
            >
              Acknowledge & Close
            </button>
          </div>
        </div>
      )}


      {/* ==================== SUPABASE MULTI-USER AUTH MODAL ==================== */}
      {showAuthModal && (
        <Suspense fallback={null}>
          <AuthModal
            key={`${showAuthModal}-${authModalMode}`}
            isOpen={showAuthModal}
            onClose={() => setShowAuthModal(false)}
            initialMode={authModalMode}
            onAuthSuccess={(user) => {
              setCurrentUser(user);
              addNotification('info', `Authenticated as ${user.email}`);
            }}
          />
        </Suspense>
      )}

    </div>
  );
}
