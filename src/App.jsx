import React, { useState, useEffect, useRef } from 'react';
import { 
  Activity, Cpu, Eye, Shield, Heart, Sliders, Tv, Users, Bell, Send, 
  Mic, MicOff, Sun, Moon, Lock, Unlock, Settings, Layers, TrendingUp, 
  Plus, Phone, Mail, MapPin, AlertTriangle, Play, Square, Camera, Check, 
  Search, Award, BookOpen, Terminal, ArrowRight, Clock, UserCheck, 
  RefreshCw, FileText, Brain, ChevronRight, MessageSquare, Database, Share2
} from 'lucide-react';
import { 
  AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell, 
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, 
  Legend, LineChart, Line, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar
} from 'recharts';

// Custom simulated database stored in localStorage
const DEFAULT_LOGS = [
  { id: 1, time: '20:15:32', user: 'Subject_Alpha', activity: 'Walking', status: 'Optimal', confidence: 98.4 },
  { id: 2, time: '20:16:11', user: 'Subject_Beta', activity: 'Running', status: 'Optimal', confidence: 99.1 },
  { id: 3, time: '20:17:05', user: 'Elderly_Care_Room_4', activity: 'Sleeping', status: 'Optimal', confidence: 97.5 },
  { id: 4, time: '20:18:40', user: 'Driver_A_Truck_3', activity: 'Sitting', status: 'Warning: High Fatigue', confidence: 94.2 },
  { id: 5, time: '20:19:15', user: 'Subject_Alpha', activity: 'Falling', status: 'CRITICAL: FALL DETECTED', confidence: 98.9 }
];

export default function App() {
  // Navigation & Page State
  const [activeTab, setActiveTab] = useState('home');
  const [theme] = useState('dark'); // Light mode removed — always dark
  
  // Real-time tracking simulation state
  const [currentActivity, setCurrentActivity] = useState('walking');
  const [isTracking, setIsTracking] = useState(true);
  const [useWebcam, setUseWebcam] = useState(false);
  const [confidenceScore, setConfidenceScore] = useState(98.4);
  const [motionHeatmapValue, setMotionHeatmapValue] = useState(65);
  const [trackingLogs, setTrackingLogs] = useState(() => {
    const saved = localStorage.getItem('lifetrace_logs');
    return saved ? JSON.parse(saved) : DEFAULT_LOGS;
  });

  // Authentication State
  const [isAuthenticated, setIsAuthenticated] = useState(false);

  // Apply theme to html element
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);
  const [showLoginModal, setShowLoginModal] = useState(false);
  const [loginUsername, setLoginUsername] = useState('');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginError, setLoginError] = useState('');
  const [adminSimSpeed, setAdminSimSpeed] = useState(1);

  // Chatbot State
  const [chatbotOpen, setChatbotOpen] = useState(false);
  const [chatInput, setChatInput] = useState('');
  const [chatMessages, setChatMessages] = useState([
    { id: 1, text: "Hello! I am Lifetrace AI, your Human Activity Recognition assistant. Ask me anything about our HAR models, CNN/LSTM architectures, or real-time patient monitoring solutions!", sender: 'ai' }
  ]);

  // Voice Assistant State
  const [voiceActive, setVoiceActive] = useState(false);
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [voiceSupported, setVoiceSupported] = useState(false);

  // Notification System
  const [notifications, setNotifications] = useState([
    { id: 1, type: 'critical', text: 'Fall Detected in Ward 4B - Alert Dispatched', time: 'Just Now' },
    { id: 2, type: 'warning', text: 'Driver Truck_09 Fatigue Level Elevated (89%)', time: '5m ago' }
  ]);

  // Canvas and Webcam Refs
  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  // MoveNet Pose Estimation Refs and State
  const detectorRef = useRef(null);
  const latestPoseRef = useRef(null);
  const [modelLoading, setModelLoading] = useState(false);
  const [modelError, setModelError] = useState(false);
  const lastHeuristicTimeRef = useRef(0);
  const lastHeadYRef = useRef(null);

  // Telemetry Session Recording State
  const [recordingActive, setRecordingActive] = useState(false);
  const [recordedLogs, setRecordedLogs] = useState([]);

  // Interactive Neural Network Builder State
  const [customLayers, setCustomLayers] = useState([
    { id: 1, type: 'Conv2D', filters: 32, kernelSize: '3x3', activation: 'relu' },
    { id: 2, type: 'MaxPooling2D', poolSize: '2x2' },
    { id: 3, type: 'Flatten' },
    { id: 4, type: 'LSTM', units: 64, dropout: 0.2 },
    { id: 5, type: 'Dense', units: 32, activation: 'relu' },
    { id: 6, type: 'Dense', units: 6, activation: 'softmax' }
  ]);
  const [epochsCount, setEpochsCount] = useState(25);
  const [learningRate, setLearningRate] = useState(0.001);
  const [batchSize, setBatchSize] = useState(32);
  const [optimizer, setOptimizer] = useState('Adam');
  
  const [trainingState, setTrainingState] = useState('idle'); // idle, training, completed
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [epochLogs, setEpochLogs] = useState([]);
  const [trainingHistory, setTrainingHistory] = useState([]);

  // Voice Command Setup
  useEffect(() => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      setVoiceSupported(true);
    }
  }, []);

  // Voice assistant trigger
  const toggleVoiceAssistant = () => {
    if (!voiceSupported) {
      addNotification('error', 'Voice recognition not supported in this browser.');
      return;
    }

    if (voiceActive) {
      setVoiceActive(false);
      return;
    }

    setVoiceActive(true);
    setVoiceTranscript('Listening for command...');
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.lang = 'en-US';
    recognition.interimResults = false;

    recognition.onresult = (event) => {
      const command = event.results[0][0].transcript.toLowerCase();
      setVoiceTranscript(`"${command}"`);
      handleVoiceCommand(command);
    };

    recognition.onerror = (event) => {
      setVoiceActive(false);
      const errMsg = event.error === 'not-allowed'
        ? 'Microphone access denied. Please allow mic permissions.'
        : event.error === 'no-speech'
        ? 'No speech detected. Please try again.'
        : `Speech recognition error: ${event.error}`;
      setVoiceTranscript(errMsg);
      addNotification('error', errMsg);
    };

    recognition.onend = () => {
      setVoiceActive(false);
    };

    recognition.start();
  };

  const handleVoiceCommand = (command) => {
    if (command.includes('home')) {
      setActiveTab('home');
      speak("Navigating to Home page");
    } else if (command.includes('about')) {
      setActiveTab('about');
      speak("Navigating to About page");
    } else if (command.includes('solution') || command.includes('service')) {
      setActiveTab('solutions');
      speak("Navigating to Solutions page");
    } else if (command.includes('live') || command.includes('track') || command.includes('webcam')) {
      setActiveTab('live');
      speak("Navigating to Live Activity Detection");
    } else if (command.includes('dashboard') || command.includes('chart')) {
      setActiveTab('dashboard');
      speak("Navigating to AI Dashboard");
    } else if (command.includes('research') || command.includes('model') || command.includes('lstm')) {
      setActiveTab('research');
      speak("Navigating to Research and Technology");
    } else if (command.includes('contact')) {
      setActiveTab('contact');
      speak("Navigating to Contact page");
    } else if (command.includes('dark')) {
      speak("Already in dark mode. Dark theme is always active.");
      addNotification('info', 'Dark mode is the only theme — always active.');
    } else {
      speak(`Received command: ${command}. Try saying: 'Go to dashboard' or 'Go to live tracking'.`);
    }
  };

  const speak = (text) => {
    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.0;
      window.speechSynthesis.speak(utterance);
    }
  };

  // Push notification helper
  const addNotification = (type, text) => {
    const newNotif = {
      id: Date.now(),
      type,
      text,
      time: 'Just Now'
    };
    setNotifications(prev => [newNotif, ...prev.slice(0, 4)]);
  };

  // Simulate Random Notifications
  useEffect(() => {
    const interval = setInterval(() => {
      const rand = Math.random();
      if (rand < 0.15) {
        const events = [
          { type: 'info', text: 'AI Model Re-trained with Scikit-learn (Accuracy: 99.4%)' },
          { type: 'warning', text: 'Wearable Sensor #402 reported low battery (15%)' },
          { type: 'info', text: 'Smart Healthcare Pipeline optimal - 1,480 active nodes' },
          { type: 'critical', text: 'Fall Alert: Subject_Gamma in Room 102 (Confidence: 97.9%)' }
        ];
        const selected = events[Math.floor(Math.random() * events.length)];
        addNotification(selected.type, selected.text);
      }
    }, 15000);

    return () => clearInterval(interval);
  }, []);

  // Sync logs in localStorage
  useEffect(() => {
    localStorage.setItem('lifetrace_logs', JSON.stringify(trackingLogs));
  }, [trackingLogs]);

  // Webcam access logic
  useEffect(() => {
    if (useWebcam && activeTab === 'live') {
      navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
        .then(stream => {
          streamRef.current = stream;
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            videoRef.current.play();
          }
        })
        .catch(err => {
          console.error("Camera access blocked: ", err);
          addNotification('error', 'Camera access blocked. Reverting to interactive simulation.');
          setUseWebcam(false);
        });
    } else {
      stopWebcam();
    }
    return () => stopWebcam();
  }, [useWebcam, activeTab]);

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
  };

  // MoveNet Detector Loading logic
  useEffect(() => {
    const loadDetector = async () => {
      if (window.poseDetection && window.tf && !detectorRef.current) {
        try {
          setModelLoading(true);
          await window.tf.ready();
          const detector = await window.poseDetection.createDetector(
            window.poseDetection.SupportedModels.MoveNet,
            { modelType: window.poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
          );
          detectorRef.current = detector;
          setModelLoading(false);
          addNotification('info', 'MoveNet Pose Estimation Model Online!');
        } catch (err) {
          console.error("Failed to load MoveNet model: ", err);
          setModelError(true);
          setModelLoading(false);
          addNotification('error', 'Failed to initialize MoveNet detector.');
        }
      }
    };

    if (useWebcam && activeTab === 'live' && !detectorRef.current) {
      loadDetector();
    }
  }, [useWebcam, activeTab]);

  // Decoupled asynchronous pose tracking loop (runs at ~25 FPS inference target)
  useEffect(() => {
    let active = true;

    const detectPoseLoop = async () => {
      if (!active) return;
      if (useWebcam && activeTab === 'live' && detectorRef.current && videoRef.current && videoRef.current.readyState === videoRef.current.HAVE_ENOUGH_DATA) {
        try {
          const poses = await detectorRef.current.estimatePoses(videoRef.current);
          if (poses && poses.length > 0) {
            // Mirror coordinate x values to match mirrored camera view
            const width = videoRef.current.width || 640;
            const flippedKeypoints = poses[0].keypoints.map(kp => ({
               ...kp,
               x: width - kp.x
            }));
            latestPoseRef.current = { ...poses[0], keypoints: flippedKeypoints };
            
            // Auto-classify user activities dynamically based on joints coordinates
            classifyKinematics(flippedKeypoints);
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
  }, [useWebcam, activeTab, detectorRef.current]);

  // Physical geometry-based heuristics mapping skeleton joints to HAR states
  const classifyKinematics = (keypoints) => {
    const now = Date.now();
    if (now - lastHeuristicTimeRef.current < 250) return; // run 4 times per second
    lastHeuristicTimeRef.current = now;

    const nose = keypoints[0];
    const lShoulder = keypoints[5];
    const rShoulder = keypoints[6];
    const lHip = keypoints[11];
    const rHip = keypoints[12];
    const lKnee = keypoints[13];
    const rKnee = keypoints[14];
    const lAnkle = keypoints[15];
    const rAnkle = keypoints[16];

    const minConfidence = 0.25;
    if (!nose || !lShoulder || !rShoulder || !lHip || !rHip) return;
    if (nose.score < minConfidence || lShoulder.score < minConfidence || rShoulder.score < minConfidence) return;

    const headY = nose.y;
    const shoulderY = (lShoulder.y + rShoulder.y) / 2;
    const hipY = (lHip.y + rHip.y) / 2;
    const hipX = (lHip.x + rHip.x) / 2;

    const torsoHeight = Math.abs(hipY - shoulderY);
    
    let headVelocityY = 0;
    if (lastHeadYRef.current !== null) {
      headVelocityY = headY - lastHeadYRef.current;
    }
    lastHeadYRef.current = headY;

    // 1. FALL DETECTION
    const isHorizontalLayout = torsoHeight < 40 && Math.abs(nose.x - hipX) > 85;
    if (headVelocityY > 45 || isHorizontalLayout) {
      setCurrentActivity('falling');
      const mockConf = 95 + Math.random() * 4.5;
      setConfidenceScore(mockConf);
      setMotionHeatmapValue(95);
      return;
    }

    // 2. JUMPING
    if (headVelocityY < -18) {
      setCurrentActivity('jumping');
      setConfidenceScore(95.4);
      setMotionHeatmapValue(80);
      return;
    }

    // 3. SLEEPING
    const isLayingDown = Math.abs(nose.y - hipY) < 35 && Math.abs(nose.x - hipX) > 95;
    if (isLayingDown) {
      setCurrentActivity('sleeping');
      setConfidenceScore(98.3);
      setMotionHeatmapValue(10);
      return;
    }

    // 4. SITTING
    if (lKnee && rKnee && lAnkle && rAnkle && lKnee.score > minConfidence && rKnee.score > minConfidence) {
      const kneeY = (lKnee.y + rKnee.y) / 2;
      const ankleY = (lAnkle.y + rAnkle.y) / 2;
      const thighLength = Math.abs(hipY - kneeY);
      const shinLength = Math.abs(kneeY - ankleY);
      
      if (thighLength < shinLength * 0.75 && hipY > shoulderY + 45) {
        setCurrentActivity('sitting');
        setConfidenceScore(96.9);
        setMotionHeatmapValue(25);
        return;
      }
    }

    // 5. RUNNING & WALKING
    if (lAnkle && rAnkle && lAnkle.score > minConfidence && rAnkle.score > minConfidence) {
      const ankleDist = Math.abs(lAnkle.x - rAnkle.x);
      if (ankleDist > 75) {
        setCurrentActivity('running');
        setConfidenceScore(97.8);
        setMotionHeatmapValue(88);
        return;
      } else if (ankleDist > 35) {
        setCurrentActivity('walking');
        setConfidenceScore(98.9);
        setMotionHeatmapValue(62);
        return;
      }
    }

    // 6. DEFAULT STANDING
    setCurrentActivity('standing');
    setConfidenceScore(99.2);
    setMotionHeatmapValue(48);
  };

  // Telemetry Recorder interval log loop
  useEffect(() => {
    let recorderInterval;
    if (recordingActive) {
      addNotification('info', 'Telemetry Session Recording Started.');
      recorderInterval = setInterval(() => {
        const timeStr = new Date().toTimeString().split(' ')[0];
        const newLogEntry = {
          id: Date.now(),
          time: timeStr,
          activity: currentActivity.charAt(0).toUpperCase() + currentActivity.slice(1),
          confidence: parseFloat(confidenceScore.toFixed(2)),
          latency: parseFloat((10 + Math.random() * 3).toFixed(1)),
          heatmap: motionHeatmapValue,
          mode: useWebcam ? 'Real-Time Webcam Pose' : 'Physics Simulator'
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

    const headers = ['Timestamp', 'Activity', 'Confidence (%)', 'Latency (ms)', 'Sensory Heatmap (%)', 'Tracking Mode'];
    const rows = recordedLogs.map(log => [
      log.time,
      log.activity,
      log.confidence,
      log.latency,
      log.heatmap,
      log.mode
    ]);

    const csvContent = "data:text/csv;charset=utf-8," 
      + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `lifetrace_telemetry_${Date.now()}.csv`);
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
    link.setAttribute("download", `lifetrace_telemetry_${Date.now()}.json`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    addNotification('info', 'Telemetry JSON Dataset exported successfully!');
  };

  // Layer CRUD methods for NN Builder
  const addCustomLayer = (type) => {
    let newLayer = { id: Date.now() };
    if (type === 'Conv2D') {
      newLayer = { ...newLayer, type: 'Conv2D', filters: 32, kernelSize: '3x3', activation: 'relu' };
    } else if (type === 'MaxPooling2D') {
      newLayer = { ...newLayer, type: 'MaxPooling2D', poolSize: '2x2' };
    } else if (type === 'LSTM') {
      newLayer = { ...newLayer, type: 'LSTM', units: 64, dropout: 0.2 };
    } else if (type === 'Dense') {
      newLayer = { ...newLayer, type: 'Dense', units: 64, activation: 'relu' };
    } else {
      newLayer = { ...newLayer, type: 'Flatten' };
    }
    // Insert before the output layer
    setCustomLayers(prev => {
      const copy = [...prev];
      copy.splice(copy.length - 1, 0, newLayer);
      return copy;
    });
    addNotification('info', `Added custom ${type} layer to network pipeline.`);
  };

  const removeCustomLayer = (id) => {
    if (customLayers.length <= 2) {
      addNotification('error', 'Cannot remove essential network input/output boundaries.');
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
      'Compiling Sequential Deep Kinematic Architecture...',
      `Optimizer: ${optimizer} | Base Learning Rate: ${learningRate} | Batch Size: ${batchSize}`,
      'Extracting gait visual keypoints and spatial IMU metrics...',
      'Initializing layers with random Xavier weight mappings...'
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
      const noise = (Math.random() - 0.5) * 1.5;
      
      const acc = parseFloat((55 + (44.4 * progressRatio) + noise).toFixed(2));
      const loss = parseFloat((0.82 - (0.78 * progressRatio) + (Math.random() * 0.04)).toFixed(3));
      
      const newHistoryEntry = {
        epoch,
        accuracy: acc,
        loss: loss,
        val_accuracy: parseFloat((acc - 2.1 + (Math.random() * 0.9)).toFixed(2)),
        val_loss: parseFloat((loss + 0.04 + (Math.random() * 0.02)).toFixed(3))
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
          
          // Draw video context if webcam is active
          if (useWebcam && videoRef.current && videoRef.current.readyState === videoRef.current.HAVE_ENOUGH_DATA) {
            // Draw mirrored camera feed
            ctx.save();
            ctx.translate(canvasRef.current.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(videoRef.current, 0, 0, canvasRef.current.width, canvasRef.current.height);
            ctx.restore();

            // futuristic scanner overlay
            ctx.fillStyle = 'rgba(6, 182, 212, 0.12)';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
          } else {
            // cyber grid backdrop
            ctx.fillStyle = '#05021a';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            
            // Neon scan lines
            ctx.strokeStyle = 'rgba(124, 58, 237, 0.05)';
            ctx.lineWidth = 1;
            for(let i=0; i<canvasRef.current.width; i+=40) {
              ctx.beginPath();
              ctx.moveTo(i, 0);
              ctx.lineTo(i, canvasRef.current.height);
              ctx.stroke();
            }
            for(let i=0; i<canvasRef.current.height; i+=40) {
              ctx.beginPath();
              ctx.moveTo(0, i);
              ctx.lineTo(canvasRef.current.width, i);
              ctx.stroke();
            }
          }

          if (isTracking) {
            if (useWebcam && latestPoseRef.current) {
              drawRealSkeleton(ctx, latestPoseRef.current.keypoints);
            } else {
              drawSkeleton(ctx, time, currentActivity);
            }
          } else {
            // Draw standby HUD
            ctx.fillStyle = 'rgba(239, 68, 68, 0.2)';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            ctx.fillStyle = '#ef4444';
            ctx.font = '24px Outfit, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('STANDBY - MOTION TRACKING PAUSED', canvasRef.current.width / 2, canvasRef.current.height / 2);
          }

          // Draw loading indicator overlay if model is loading
          if (useWebcam && modelLoading) {
            ctx.fillStyle = 'rgba(3, 0, 20, 0.82)';
            ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            ctx.fillStyle = '#06b6d4';
            ctx.font = '16px Outfit, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('LOADING MOVENET AI ARCHITECTURE...', canvasRef.current.width / 2, canvasRef.current.height / 2 - 10);
            ctx.font = '10px Courier New';
            ctx.fillStyle = 'rgba(6, 182, 212, 0.6)';
            ctx.fillText('Initializing TensorFlow.js WebGL Core & Keypoint Meshes', canvasRef.current.width / 2, canvasRef.current.height / 2 + 18);
          }
        }
      }
      animationId = requestAnimationFrame(render);
    };

    render();
    return () => cancelAnimationFrame(animationId);
  }, [currentActivity, isTracking, useWebcam, adminSimSpeed, modelLoading]);

  // Helper to draw real keypoint-based pose skeleton from MoveNet
  function drawRealSkeleton(ctx, keypoints) {
    const minConfidence = 0.3;

    // Helper to draw bone line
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

    // Helper to draw joint dot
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

    // Connect face nodes
    drawBone(0, 1, 'rgba(6, 182, 212, 0.3)');
    drawBone(0, 2, 'rgba(6, 182, 212, 0.3)');
    drawBone(1, 3, 'rgba(6, 182, 212, 0.3)');
    drawBone(2, 4, 'rgba(6, 182, 212, 0.3)');

    // Torso links
    drawBone(5, 6, cTorso);
    drawBone(5, 11, cTorso);
    drawBone(6, 12, cTorso);
    drawBone(11, 12, cTorso);

    // Left Arm links
    drawBone(5, 7, cArmL);
    drawBone(7, 9, cArmL);

    // Right Arm links
    drawBone(6, 8, cArmR);
    drawBone(8, 10, cArmR);

    // Left Leg links
    drawBone(11, 13, cLegL);
    drawBone(13, 15, cLegL);

    // Right Leg links
    drawBone(12, 14, cLegR);
    drawBone(14, 16, cLegR);

    // Draw all joints
    for (let i = 0; i < 17; i++) {
      if (i === 0) {
        // Head / Nose node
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

    // Render glowing overlays
    const head = keypoints[0];
    const hip = keypoints[11];
    const handL = keypoints[9];
    const footL = keypoints[15];

    ctx.fillStyle = '#06b6d4';
    ctx.font = '11px Courier New';
    ctx.textAlign = 'left';
    ctx.fillText(`SYSTEM STATUS: OPTIMAL ACTIVE AI`, 45, 55);
    ctx.fillText(`AI CONFIDENCE: ${confidenceScore.toFixed(1)}%`, 45, 70);
    ctx.fillText(`ESTIMATION: ${currentActivity.toUpperCase()}`, 45, 85);
    ctx.fillText(`FRAME LATENCY: ${(9 + Math.random()*2).toFixed(1)}ms`, 45, 100);

    const targetW = ctx.canvas.width;
    if (head && head.score > minConfidence) ctx.fillText(`HEAD:  [X:${(head.x * (targetW / 640)).toFixed(0)}, Y:${(head.y * (ctx.canvas.height / 480)).toFixed(0)}]`, targetW - 180, 55);
    if (hip && hip.score > minConfidence) ctx.fillText(`SPINE: [X:${(hip.x * (targetW / 640)).toFixed(0)}, Y:${(hip.y * (ctx.canvas.height / 480)).toFixed(0)}]`, targetW - 180, 70);
    if (handL && handL.score > minConfidence) ctx.fillText(`L_HAND:[X:${(handL.x * (targetW / 640)).toFixed(0)}, Y:${(handL.y * (ctx.canvas.height / 480)).toFixed(0)}]`, targetW - 180, 85);
    if (footL && footL.score > minConfidence) ctx.fillText(`L_FOOT:[X:${(footL.x * (targetW / 640)).toFixed(0)}, Y:${(footL.y * (ctx.canvas.height / 480)).toFixed(0)}]`, targetW - 180, 100);

    // Dynamic targeting circle overlay
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(ctx.canvas.width / 2, ctx.canvas.height / 2, 140 + Math.sin(Date.now() * 0.005) * 6, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Helper to draw skeleton
  function drawSkeleton(ctx, time, activity) {
    const cx = ctx.canvas.width / 2;
    const cy = ctx.canvas.height / 2;

    // Draw scanning HUD borders
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.4)';
    ctx.lineWidth = 1;
    ctx.strokeRect(30, 30, ctx.canvas.width - 60, ctx.canvas.height - 60);

    // Coordinate variables based on physical activity simulations
    let headY = cy - 70;
    let headX = cx;
    let shoulderY = cy - 40;
    let hipY = cy + 20;
    let kneeLY = cy + 70, kneeRY = cy + 70;
    let footLY = cy + 120, footRY = cy + 120;
    let handLY = cy - 10, handRY = cy - 10;
    let elbowLY = cy - 30, elbowRY = cy - 30;
    
    let kneeLX = cx - 25, kneeRX = cx + 25;
    let footLX = cx - 30, footRX = cx + 30;
    let handLX = cx - 50, handRX = cx + 50;
    let elbowLX = cx - 45, elbowRX = cx + 45;

    // Activity Physics Logic
    if (activity === 'walking') {
      const swing = Math.sin(time * 0.08);
      kneeLX += swing * 18;
      kneeRX += -swing * 18;
      footLX += swing * 28;
      footRX += -swing * 28;
      
      handLX += -swing * 25;
      handRX += swing * 25;
      elbowLX += -swing * 15;
      elbowRX += swing * 15;
      headY += Math.abs(Math.sin(time * 0.16)) * 4;
    } else if (activity === 'running') {
      const swing = Math.sin(time * 0.16);
      kneeLX += swing * 30;
      kneeRX += -swing * 30;
      footLX += swing * 45;
      footRX += -swing * 45;
      footLY -= Math.abs(Math.sin(time * 0.16)) * 15;
      footRY -= Math.abs(Math.sin(time * 0.16 + Math.PI)) * 15;

      handLX += -swing * 40;
      handRX += swing * 40;
      headY += Math.abs(Math.sin(time * 0.32)) * 10;
      headX += 8; // lean forward
    } else if (activity === 'jumping') {
      const height = Math.max(0, Math.sin(time * 0.1)) * 60;
      headY -= height;
      shoulderY -= height;
      hipY -= height;
      kneeLY -= (height - 20);
      kneeRY -= (height - 20);
      footLY -= height;
      footRY -= height;
      
      // Hands raised
      handLY = shoulderY - 50;
      handRY = shoulderY - 50;
      handLX = cx - 35;
      handRX = cx + 35;
    } else if (activity === 'sitting') {
      // Realistic chair-seated pose: upright torso, 90° knees, feet flat, arms on thighs
      const breathe = Math.sin(time * 0.04) * 2.5; // subtle breathing
      const fidget = Math.sin(time * 0.015) * 1.2;  // micro-shift

      // Upright head & torso (shifted slightly up so legs have room)
      headY = cy - 55 + breathe;
      headX = cx + fidget;
      shoulderY = cy - 20 + breathe * 0.5;
      hipY = cy + 30;

      // Thighs go horizontally outward (person sitting on chair)
      kneeLX = cx - 32; kneeRX = cx + 32;
      kneeLY = cy + 30; kneeRY = cy + 30; // knees at same height as hips (thighs flat)

      // Shins drop straight down from knees
      footLX = cx - 32; footRX = cx + 32;
      footLY = cy + 85; footRY = cy + 85;

      // Arms rest naturally on thighs, forearms angled inward
      elbowLX = cx - 30; elbowLY = cy + 10 + breathe * 0.3;
      elbowRX = cx + 30; elbowRY = cy + 10 + breathe * 0.3;
      handLX = cx - 20; handLY = cy + 35;
      handRX = cx + 20; handRY = cy + 35;
    } else if (activity === 'sleeping') {
      // Horizontal pose
      const floatVal = Math.sin(time * 0.04) * 3;
      headX = cx - 90;
      headY = cy + 30 + floatVal;
      shoulderY = cy + 30;
      hipY = cy + 30;
      
      kneeLX = cx + 20; kneeRX = cx + 20;
      kneeLY = cy + 30; kneeRY = cy + 30;
      
      footLX = cx + 90; footRX = cx + 90;
      footLY = cy + 30; footRY = cy + 30;
      
      handLX = cx - 10; handRX = cx - 10;
      handLY = cy + 20; handRY = cy + 20;
    } else if (activity === 'falling') {
      // Rotate subject representing a dramatic fall
      const fallCycle = (time % 50) / 50;
      const angle = fallCycle * Math.PI / 2.2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      
      headX = cx - 80 * cosA;
      headY = cy + 70 * sinA;
      shoulderY = cy + 40 * sinA;
      hipY = cy + 60;
      
      footLX = cx + 70 * cosA; footRX = cx + 65 * cosA;
      footLY = cy + 80; footRY = cy + 85;
      
      handLX = cx - 50; handLY = cy - 10;
      handRX = cx + 10; handRY = cy - 20;
    } else { // standing
      const breathing = Math.sin(time * 0.05) * 3;
      headY += breathing;
      shoulderY += breathing * 0.6;
    }

    // Render skeleton linkages
    const drawBone = (x1, y1, x2, y2, color) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };

    const drawJoint = (x, y, color) => {
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fill();
      
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.4)';
      ctx.lineWidth = 2;
      ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.lineWidth = 4;
    };

    // Color definitions
    const cHead = '#06b6d4';
    const cTorso = '#9333ea';
    const cArmL = '#06b6d4';
    const cArmR = 'rgba(6, 182, 212, 0.5)';
    const cLegL = '#a855f7';
    const cLegR = 'rgba(168, 85, 247, 0.5)';

    ctx.lineWidth = 4;
    ctx.lineCap = 'round';

    // Draw torso
    drawBone(headX, headY, headX, shoulderY, cTorso);
    drawBone(headX, shoulderY, cx, hipY, cTorso);
    
    // Draw arms
    drawBone(headX, shoulderY, elbowLX, elbowLY, cArmL);
    drawBone(elbowLX, elbowLY, handLX, handLY, cArmL);
    drawBone(headX, shoulderY, elbowRX, elbowRY, cArmR);
    drawBone(elbowRX, elbowRY, handRX, handRY, cArmR);

    // Draw legs
    drawBone(cx, hipY, kneeLX, kneeLY, cLegL);
    drawBone(kneeLX, kneeLY, footLX, footLY, cLegL);
    drawBone(cx, hipY, kneeRX, kneeRY, cLegR);
    drawBone(kneeRX, kneeRY, footRX, footRY, cLegR);

    // Draw joint nodes
    drawJoint(headX, shoulderY, '#a855f7');
    drawJoint(cx, hipY, '#9333ea');
    drawJoint(elbowLX, elbowLY, '#06b6d4');
    drawJoint(elbowRX, elbowRY, '#06b6d4');
    drawJoint(handLX, handLY, '#22d3ee');
    drawJoint(handRX, handRY, '#22d3ee');
    drawJoint(kneeLX, kneeLY, '#a855f7');
    drawJoint(kneeRX, kneeRY, '#a855f7');
    drawJoint(footLX, footLY, '#c084fc');
    drawJoint(footRX, footRY, '#c084fc');

    // Head
    ctx.beginPath();
    ctx.fillStyle = cHead;
    ctx.arc(headX, headY, 15, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.6)';
    ctx.arc(headX, headY, 20, 0, Math.PI * 2);
    ctx.stroke();

    // Render glowing overlays
    ctx.fillStyle = '#06b6d4';
    ctx.font = '11px Courier New';
    ctx.textAlign = 'left';
    ctx.fillText(`SYSTEM STATUS: OPTIMAL`, 45, 55);
    ctx.fillText(`AI CONFIDENCE: ${confidenceScore.toFixed(1)}%`, 45, 70);
    ctx.fillText(`ESTIMATION: ${activity.toUpperCase()}`, 45, 85);
    ctx.fillText(`FRAME LATENCY: ${(12 + Math.sin(time*0.05)*2).toFixed(1)}ms`, 45, 100);

    // Glowing coordinate box
    ctx.fillText(`HEAD:  [X:${headX.toFixed(0)}, Y:${headY.toFixed(0)}]`, ctx.canvas.width - 180, 55);
    ctx.fillText(`SPINE: [X:${cx.toFixed(0)}, Y:${hipY.toFixed(0)}]`, ctx.canvas.width - 180, 70);
    ctx.fillText(`LEFT HAND: [X:${handLX.toFixed(0)}, Y:${handLY.toFixed(0)}]`, ctx.canvas.width - 180, 85);
    ctx.fillText(`LEFT FOOT: [X:${footLX.toFixed(0)}, Y:${footLY.toFixed(0)}]`, ctx.canvas.width - 180, 100);

    // Target tracking circle overlay
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, 140 + Math.sin(time*0.06)*8, 0, Math.PI * 2);
    ctx.stroke();
    
    // Draw target marker crosshairs
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.3)';
    ctx.beginPath(); ctx.moveTo(cx - 150, cy); ctx.lineTo(cx - 130, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx + 130, cy); ctx.lineTo(cx + 150, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy - 150); ctx.lineTo(cx, cy - 130); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy + 130); ctx.lineTo(cx, cy + 150); ctx.stroke();
  }

  // Handle live detection log injection
  const triggerSimulationPrediction = (activityName) => {
    setCurrentActivity(activityName);
    const mockConf = 92 + Math.random() * 7.9;
    setConfidenceScore(mockConf);
    setMotionHeatmapValue(Math.floor(50 + Math.random() * 45));

    const newLog = {
      id: Date.now(),
      time: new Date().toTimeString().split(' ')[0],
      user: 'Web_Console_Active',
      activity: activityName.charAt(0).toUpperCase() + activityName.slice(1),
      status: activityName === 'falling' ? 'CRITICAL: FALL DETECTED' : activityName === 'sleeping' ? 'Optimal (Sleep)' : 'Optimal',
      confidence: parseFloat(mockConf.toFixed(1))
    };
    setTrackingLogs(prev => [newLog, ...prev.slice(0, 10)]);

    if (activityName === 'falling') {
      addNotification('critical', 'CRITICAL FALL ALIGNED: Simulated subject reported dynamic deceleration.');
    } else {
      addNotification('info', `Simulating activity change to: ${activityName.toUpperCase()}`);
    }
  };

  // Secure admin login submission
  const handleAdminLogin = (e) => {
    e.preventDefault();
    if (loginUsername === 'admin' && loginPassword === 'admin') {
      setIsAuthenticated(true);
      setShowLoginModal(false);
      setLoginError('');
      addNotification('info', 'Secure Admin authorization verified.');
    } else {
      setLoginError('Invalid enterprise credentials. Try admin/admin');
    }
  };

  // Chatbot question processing
  const handleChatSubmit = (e) => {
    e.preventDefault();
    if (!chatInput.trim()) return;

    const userMsg = { id: Date.now(), text: chatInput, sender: 'user' };
    setChatMessages(prev => [...prev, userMsg]);
    const prompt = chatInput.toLowerCase();
    setChatInput('');

    // Preprogrammed AI replies
    setTimeout(() => {
      let aiResponse = "I process deep spatial coordinates to decode physical behaviors. Can you clarify how you plan to integrate our HAR APIs?";
      
      if (prompt.includes('har') || prompt.includes('activity')) {
        aiResponse = "Human Activity Recognition (HAR) extracts body kinematics from smart sensors or computer vision. We deploy high-fidelity LSTM and CNN networks to accurately separate activities like walking, running, falling, sleeping, or driver fatigue.";
      } else if (prompt.includes('fall') || prompt.includes('elderly')) {
        aiResponse = "Our elderly fall detection architecture boasts 99.4% accuracy. Upon detection, it instantly notifies critical medical services while logging spatial dynamics into secure FHIR and HL7 compliant databases.";
      } else if (prompt.includes('model') || prompt.includes('cnn') || prompt.includes('lstm') || prompt.includes('tensorflow')) {
        aiResponse = "We leverage combined CNN-LSTM deep models. The CNN slices spatial visual features from MediaPipe skeletons, while the LSTM evaluates sequential frame parameters to identify long-term dynamic behaviors.";
      } else if (prompt.includes('contact') || prompt.includes('email') || prompt.includes('location')) {
        aiResponse = "You can contact our engineering lead Logith at logiththiru@gmail.com. Our primary R&D office is based at No. 14, Sanjai Nagar, 1st Cross, Near Karur Polytechnic, Karur - 639002.";
      } else if (prompt.includes('webcam') || prompt.includes('live')) {
        aiResponse = "To launch real-time estimation, simply navigate to the 'LIVE DETECT' tab. Switch on your webcam or engage our detailed interactive physical simulator to see skeleton joint maps instantly!";
      } else if (prompt.includes('price') || prompt.includes('enterprise') || prompt.includes('cost')) {
        aiResponse = "For enterprise volume licensing, SDK integrations, or smart healthcare hospital deployments, please submit our Corporate Inquiry form in the 'CONTACT' tab and our specialists will arrange an NDA consultation.";
      }

      setChatMessages(prev => [...prev, { id: Date.now() + 1, text: aiResponse, sender: 'ai' }]);
    }, 800);
  };

  // Mock dashboard analytics data
  const weeklyActivityData = [
    { name: 'Mon', Walking: 2.4, Running: 0.8, Sitting: 6.2, Sleep: 7.5 },
    { name: 'Tue', Walking: 3.1, Running: 1.2, Sitting: 5.5, Sleep: 8.0 },
    { name: 'Wed', Walking: 1.8, Running: 0.5, Sitting: 7.8, Sleep: 6.8 },
    { name: 'Thu', Walking: 2.8, Running: 1.5, Sitting: 6.0, Sleep: 7.2 },
    { name: 'Fri', Walking: 3.5, Running: 2.1, Sitting: 4.8, Sleep: 7.9 },
    { name: 'Sat', Walking: 4.2, Running: 3.0, Sitting: 3.2, Sleep: 8.5 },
    { name: 'Sun', Walking: 3.8, Running: 2.5, Sitting: 3.0, Sleep: 9.0 },
  ];

  const modelPerformanceData = [
    { name: 'Walk', CNN: 97.4, LSTM: 96.1, 'CNN-LSTM': 99.2 },
    { name: 'Run', CNN: 96.8, LSTM: 95.8, 'CNN-LSTM': 98.9 },
    { name: 'Fall', CNN: 94.2, LSTM: 97.1, 'CNN-LSTM': 99.4 },
    { name: 'Sit', CNN: 98.1, LSTM: 94.2, 'CNN-LSTM': 98.7 },
    { name: 'Sleep', CNN: 95.5, LSTM: 98.4, 'CNN-LSTM': 99.1 },
    { name: 'Jumping', CNN: 93.9, LSTM: 95.0, 'CNN-LSTM': 98.0 },
  ];

  const distributionData = [
    { name: 'Walking', value: 35, color: '#06b6d4' },
    { name: 'Running', value: 20, color: '#3b82f6' },
    { name: 'Sitting', value: 25, color: '#8b5cf6' },
    { name: 'Sleeping', value: 15, color: '#ec4899' },
    { name: 'Other', value: 5, color: '#f59e0b' },
  ];

  return (
    <div className={`min-h-screen transition-colors duration-300 ${theme === 'dark' ? 'bg-[#030014] text-slate-200' : 'bg-slate-50 text-slate-800'}`}>
      
      {/* 1. FUTURISTIC BACKGROUND GRID & LIGHT SPOTS */}
      {theme === 'dark' && (
        <div className="absolute inset-0 overflow-hidden pointer-events-none z-0">
          <div className="absolute top-[-10%] left-[-10%] w-[60%] h-[60%] rounded-full bg-cyan-900/10 blur-[120px]" />
          <div className="absolute bottom-[20%] right-[-10%] w-[50%] h-[50%] rounded-full bg-purple-900/10 blur-[130px]" />
          <div className="absolute top-[40%] right-[15%] w-[350px] h-[350px] rounded-full bg-indigo-900/5 blur-[100px]" />
          <div className="absolute inset-0 cyber-grid opacity-30" />
        </div>
      )}

      {/* 2. CORPORATE TOP NAVBAR */}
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
              <span className="block text-[9px] font-semibold text-cyan-400 tracking-[0.25em] uppercase">
                (LI) PVT. LIMITED
              </span>
            </div>
          </div>

          {/* Desktop Navigation Links */}
          <nav className="hidden md:flex items-center space-x-1 lg:space-x-2">
            {[
              { id: 'home', label: 'Home' },
              { id: 'about', label: 'About' },
              { id: 'solutions', label: 'HAR Solutions' },
              { id: 'live', label: 'Live Detect' },
              { id: 'dashboard', label: 'AI Dashboard' },
              { id: 'research', label: 'Research & Tech' },
              { id: 'contact', label: 'Contact' }
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-3.5 py-2 rounded-lg text-sm font-medium transition-all duration-200 cursor-pointer ${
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
          <div className="flex items-center space-x-3.5">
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



            {/* Admin Lock Button */}
            <button 
              onClick={() => {
                if (isAuthenticated) {
                  setIsAuthenticated(false);
                  addNotification('info', 'Logged out from Admin Center.');
                } else {
                  setShowLoginModal(true);
                }
              }}
              className={`flex items-center space-x-1.5 px-3 py-2 rounded-lg text-xs font-semibold cursor-pointer border transition-all duration-300 ${
                isAuthenticated 
                  ? 'bg-cyan-950/40 border-cyan-500/50 text-cyan-300 shadow-[0_0_10px_rgba(6,182,212,0.15)]'
                  : 'bg-purple-950/40 border-purple-500/30 text-purple-300 hover:border-purple-500'
              }`}
            >
              {isAuthenticated ? <Unlock className="w-3.5 h-3.5" /> : <Lock className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{isAuthenticated ? 'Admin Center' : 'System Login'}</span>
            </button>
          </div>
        </div>

        {/* Global Voice Transcription Alert */}
        {voiceActive && (
          <div className="bg-cyan-950/90 text-cyan-300 px-4 py-2 text-center text-xs font-mono border-t border-cyan-500/20 z-50">
            <span className="animate-pulse">🎙️ VOICE COMMAND LISTENING:</span> {voiceTranscript} 
            <span className="ml-4 opacity-50">(Say: "go to home" · "go to dashboard" · "go to live" · "go to research" · "go to contact")</span>
          </div>
        )}
      </header>

      {/* 3. MULTI-LAYERED NOTIFICATION HUD */}
      <div className="fixed top-24 right-6 z-50 flex flex-col space-y-2.5 w-[340px] pointer-events-none">
        {notifications.map(notif => (
          <div 
            key={notif.id} 
            className={`pointer-events-auto p-3.5 rounded-lg border glass-panel transition-all duration-300 animate-float flex items-start space-x-3 ${
              notif.type === 'critical' ? 'border-red-500/40 bg-red-950/20' : 
              notif.type === 'warning' ? 'border-amber-500/40 bg-amber-950/20' : 
              'border-cyan-500/30 bg-cyan-950/15'
            }`}
          >
            <AlertTriangle className={`w-5 h-5 shrink-0 ${
              notif.type === 'critical' ? 'text-red-400' :
              notif.type === 'warning' ? 'text-amber-400' :
              'text-cyan-400'
            }`} />
            <div className="flex-1">
              <p className="text-xs font-semibold text-white">{notif.text}</p>
              <span className="text-[10px] text-slate-400 mt-1 block">{notif.time}</span>
            </div>
            <button 
              onClick={() => setNotifications(prev => prev.filter(n => n.id !== notif.id))} 
              className="text-slate-400 hover:text-white text-xs cursor-pointer"
            >
              ×
            </button>
          </div>
        ))}
      </div>

      {/* 4. MAIN PAGE DISPLAY CONTENT */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 relative z-10">

        {/* ==================== PAGE 1: HOME PAGE ==================== */}
        {activeTab === 'home' && (
          <div className="space-y-24">
            
            {/* HERO SECTION */}
            <div className="relative text-center py-20 lg:py-32 flex flex-col items-center justify-center overflow-hidden">
              {/* Spinning circular background */}
              <div className="absolute w-[500px] h-[500px] rounded-full border border-dashed border-cyan-500/20 animate-[spin_40s_linear_infinite] pointer-events-none" />
              <div className="absolute w-[300px] h-[300px] rounded-full border border-purple-500/10 animate-[spin_20s_linear_infinite_reverse] pointer-events-none" />

              <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-xs font-semibold uppercase tracking-wider mb-6 animate-float">
                <Brain className="w-3.5 h-3.5 text-cyan-400 animate-pulse" />
                <span>Next-Gen HAR deep model is online</span>
              </div>
              
              <h1 className="text-5xl md:text-7xl font-extrabold tracking-tight font-outfit max-w-4xl text-white">
                Transforming Human Motion <br />
                <span className="bg-clip-text text-transparent bg-gradient-to-r from-cyan-400 via-indigo-300 to-purple-500">
                  into Intelligent Insights
                </span>
              </h1>
              
              <p className="mt-6 text-lg md:text-xl text-slate-400 max-w-2xl font-light">
                “Intelligent Human Activity Recognition for a Smarter Future.” Elevating Smart Healthcare, Computer Vision surveillance, and real-time physical telemetry.
              </p>

              {/* Action Buttons */}
              <div className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-4.5">
                <button 
                  onClick={() => setActiveTab('live')}
                  className="w-full sm:w-auto px-8 py-4 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-semibold flex items-center justify-center space-x-2.5 cursor-pointer shadow-lg shadow-cyan-500/20 hover:shadow-cyan-400/30 transition-all active:scale-98"
                >
                  <Play className="w-4.5 h-4.5 fill-current" />
                  <span>Launch Live Demo</span>
                </button>
                <button 
                  onClick={() => setActiveTab('dashboard')}
                  className="w-full sm:w-auto px-8 py-4 rounded-xl bg-white/5 hover:bg-white/10 text-white font-semibold border border-white/10 hover:border-cyan-500/40 flex items-center justify-center space-x-2 cursor-pointer transition-all active:scale-98"
                >
                  <Sliders className="w-4.5 h-4.5" />
                  <span>Enterprise Dashboard</span>
                </button>
                <button 
                  onClick={() => setActiveTab('contact')}
                  className="w-full sm:w-auto px-8 py-4 rounded-xl text-slate-300 hover:text-white font-semibold flex items-center justify-center space-x-1 hover:underline cursor-pointer"
                >
                  <span>Contact Us</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>

              {/* HAR Dashboard & Skeleton Preview Widget */}
              <div className="mt-16 w-full max-w-5xl rounded-2xl border border-white/10 bg-[#0d0929]/50 backdrop-blur-xl p-3.5 md:p-6 shadow-2xl relative overflow-hidden scanline-container">
                <div className="flex items-center justify-between border-b border-white/10 pb-4 mb-4">
                  <div className="flex items-center space-x-2">
                    <span className="w-3 h-3 rounded-full bg-cyan-500 animate-ping" />
                    <span className="w-3 h-3 rounded-full bg-cyan-500 absolute" />
                    <span className="text-xs font-mono font-bold text-cyan-400 tracking-wider">LIFETRACE REAL-TIME CORE (Subject_Alpha)</span>
                  </div>
                  <div className="flex space-x-2">
                    <div className="w-2.5 h-2.5 rounded-full bg-red-500/70" />
                    <div className="w-2.5 h-2.5 rounded-full bg-yellow-500/70" />
                    <div className="w-2.5 h-2.5 rounded-full bg-green-500/70" />
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Live Canvas Skeleton Preview */}
                  <div className="lg:col-span-7 bg-[#05021a] rounded-xl overflow-hidden border border-cyan-500/20 relative aspect-video flex items-center justify-center">
                    <canvas 
                      ref={canvasRef} 
                      width={520} 
                      height={290} 
                      className="w-full h-full object-contain"
                    />
                  </div>

                  {/* Quick telemetry logs */}
                  <div className="lg:col-span-5 flex flex-col justify-between space-y-4">
                    <div className="space-y-3.5">
                      <div className="flex justify-between items-center bg-white/5 p-3 rounded-lg border border-white/5">
                        <span className="text-xs font-medium text-slate-400">Current Behavior</span>
                        <span className="text-sm font-bold text-cyan-400 font-outfit uppercase tracking-wider">{currentActivity}</span>
                      </div>
                      <div className="flex justify-between items-center bg-white/5 p-3 rounded-lg border border-white/5">
                        <span className="text-xs font-medium text-slate-400">AI Confidence Index</span>
                        <span className="text-sm font-bold text-purple-400 font-mono">{confidenceScore.toFixed(2)}%</span>
                      </div>
                      <div className="flex justify-between items-center bg-white/5 p-3 rounded-lg border border-white/5">
                        <span className="text-xs font-medium text-slate-400">Sensory Heatmap Strength</span>
                        <span className="text-sm font-bold text-pink-400 font-mono">{motionHeatmapValue}%</span>
                      </div>
                    </div>

                    {/* Quick activity switcher buttons to test home screen interactively */}
                    <div className="bg-white/5 rounded-xl p-4 border border-white/5">
                      <span className="text-xs font-bold text-slate-300 block mb-2 font-outfit">Simulate Body Kinematics</span>
                      <div className="grid grid-cols-3 gap-2">
                        {['walking', 'running', 'jumping', 'sitting', 'sleeping', 'falling'].map(act => (
                          <button
                            key={act}
                            onClick={() => triggerSimulationPrediction(act)}
                            className={`px-2 py-1.5 rounded text-[11px] font-semibold cursor-pointer uppercase transition-all ${
                              currentActivity === act 
                                ? 'bg-cyan-500 text-slate-950 font-bold shadow-[0_0_8px_rgba(6,182,212,0.4)]'
                                : 'bg-white/5 text-slate-300 hover:bg-white/10'
                            }`}
                          >
                            {act}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* HAR STATISTICS COUNTER SECTION */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
              {[
                { label: 'Active User Telemetries', value: '1.4M+', icon: Users, color: 'text-cyan-400 bg-cyan-950/20' },
                { label: 'AI Prediction Accuracy', value: '99.4%', icon: Cpu, color: 'text-purple-400 bg-purple-950/20' },
                { label: 'Real-time Latency Index', value: '12ms', icon: Clock, color: 'text-pink-400 bg-pink-950/20' },
                { label: 'IoT Integrated Sensors', value: '14,820', icon: Database, color: 'text-indigo-400 bg-indigo-950/20' }
              ].map((stat, idx) => (
                <div key={idx} className="p-6 rounded-xl border border-white/5 bg-white/2 hover:bg-white/5 transition-all text-center relative group">
                  <div className="absolute inset-0 rounded-xl border border-transparent group-hover:border-cyan-500/20 pointer-events-none transition-all" />
                  <div className={`w-12 h-12 rounded-lg flex items-center justify-center mx-auto mb-4 ${stat.color}`}>
                    <stat.icon className="w-6 h-6" />
                  </div>
                  <h3 className="text-3xl font-extrabold text-white font-outfit">{stat.value}</h3>
                  <p className="text-xs text-slate-400 mt-2 font-medium">{stat.label}</p>
                </div>
              ))}
            </div>

            {/* KEY TECHNOLOGIES */}
            <div className="space-y-12">
              <div className="text-center">
                <h2 className="text-3xl md:text-4xl font-bold font-outfit text-white">Advanced Technological Pillars</h2>
                <p className="text-slate-400 mt-3 max-w-xl mx-auto">Deploying bleeding-edge machine learning and computer vision frameworks to transform human behavior analysis.</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
                {[
                  {
                    title: 'Human Activity Recognition (HAR)',
                    desc: 'Decoding kinetic sensor maps and visual keypoints into precise state actions using deep spatial recurrent pipelines.',
                    icon: Activity,
                    techs: ['Time-series LSTM', 'Sensor Fusion', 'Wearable Telemetry'],
                    color: 'from-cyan-500/20 to-cyan-500/0 border-cyan-500/35 text-cyan-400'
                  },
                  {
                    title: 'Computer Vision & Pose Estimation',
                    desc: 'Real-time extraction of 3D skeletal topology and spatial meshes utilizing MediaPipe and OpenCV directly inside standard camera streams.',
                    icon: Eye,
                    techs: ['OpenCV processing', 'MediaPipe Pose', 'Mesh mapping'],
                    color: 'from-purple-500/20 to-purple-500/0 border-purple-500/35 text-purple-400'
                  },
                  {
                    title: 'Smart Healthcare & Clinical Monitoring',
                    desc: 'Non-invasive, around-the-clock behavioral analytics for elderly care, falls recognition, and intensive safety alerts.',
                    icon: Heart,
                    techs: ['HL7 FHIR database', 'Fall Alert Dispatches', 'Sleep telemetry'],
                    color: 'from-pink-500/20 to-pink-500/0 border-pink-500/35 text-pink-400'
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

            {/* FUTURE OF HAR SECTION & TESTIMONIALS */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center bg-gradient-to-tr from-[#0d0929]/70 via-[#07021c]/40 to-[#030014] p-8 md:p-12 rounded-3xl border border-white/10 relative overflow-hidden">
              <div className="lg:col-span-7 space-y-6">
                <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase block">Decoupled Telemetry Research</span>
                <h2 className="text-3xl md:text-5xl font-extrabold font-outfit text-white leading-tight">
                  Driving the Paradigm Shift in Smart Healthcare
                </h2>
                <p className="text-slate-400 leading-relaxed font-light">
                  "Our advanced CNN-LSTM networks combine spatial frames and temporal logs, decoding human movement at sub-centimeter accuracy. Lifetrace Metrics coordinates with global clinical facilities to decrease medical incident times by over 74%."
                </p>
                <div className="flex items-center space-x-4 pt-4">
                  <div className="w-12 h-12 rounded-full bg-gradient-to-tr from-cyan-400 to-purple-500 p-0.5">
                    <div className="w-full h-full rounded-full bg-[#030014] flex items-center justify-center font-bold text-white">DR</div>
                  </div>
                  <div>
                    <h4 className="text-sm font-bold text-white">Dr. Aris Thorne, Ph.D.</h4>
                    <p className="text-xs text-cyan-400">Chief Executive Medical Scientist, AI Research Labs</p>
                  </div>
                </div>
              </div>

              <div className="lg:col-span-5 bg-white/2 rounded-2xl p-6 border border-white/5 space-y-4">
                <span className="text-xs font-semibold text-slate-400 block border-b border-white/15 pb-2 uppercase font-mono">Real-world Application Case Study</span>
                <div className="space-y-3">
                  <h4 className="text-sm font-bold text-white">Smart Hospital Patient Safety Integration</h4>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Integrated Lifetrace HAR pipelines in active rehabilitation environments. Detected over 420 minor patient slips and 18 critical falls with 100% telemetry validation. Reduced hospital response latency from 4 minutes to under 8 seconds.
                  </p>
                  <div className="flex justify-between items-center pt-2">
                    <span className="text-[10px] text-cyan-400 font-bold uppercase tracking-wider">Clinical Efficacy</span>
                    <span className="text-xs font-bold text-purple-400 font-mono">99.8% Success</span>
                  </div>
                </div>
              </div>
            </div>

            {/* LATEST AI NEWS & ROADMAP */}
            <div className="space-y-12">
              <div className="flex flex-col md:flex-row md:items-end justify-between">
                <div>
                  <h2 className="text-3xl font-bold font-outfit text-white">Latest AI news & innovations</h2>
                  <p className="text-slate-400 mt-2">Keeping you updated with our technical journals and upcoming research roadmap.</p>
                </div>
                <button onClick={() => setActiveTab('research')} className="mt-4 md:mt-0 text-cyan-400 text-sm font-bold hover:underline flex items-center space-x-1 cursor-pointer">
                  <span>View All Publications</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                {[
                  {
                    title: 'Optimizing CNN-LSTM Models for Real-time Fall Detection',
                    date: 'May 18, 2026',
                    cat: 'Technical Paper',
                    desc: 'Unpacking the details of local convolutional layers paired with deep recurrent pipelines to isolate highly dynamic human acceleration anomalies.'
                  },
                  {
                    title: 'Wearable Biosensors vs. Camera Mesh Telemetry',
                    date: 'May 02, 2026',
                    cat: 'Industry Insights',
                    desc: 'An objective comparative study detailing the accuracy, latency, privacy considerations, and cost dynamics of passive pose estimation vs active sensor arrays.'
                  },
                  {
                    title: 'Smart Cities & Automated AI Surveillance Alerts',
                    date: 'April 20, 2026',
                    cat: 'Future Vision',
                    desc: 'Designing decentralized Edge AI nodes capable of predicting human behaviors and pedestrian incidents without violating personal privacy profiles.'
                  }
                ].map((news, idx) => (
                  <div key={idx} className="p-6 rounded-xl border border-white/5 bg-white/2 hover:bg-white/5 hover:border-cyan-500/20 transition-all flex flex-col justify-between">
                    <div>
                      <div className="flex justify-between items-center mb-4">
                        <span className="px-2 py-0.5 rounded bg-purple-950/40 text-purple-300 text-[10px] font-bold uppercase tracking-wider border border-purple-500/20">{news.cat}</span>
                        <span className="text-[10px] text-slate-500 font-semibold">{news.date}</span>
                      </div>
                      <h3 className="text-base font-bold text-white font-outfit leading-snug">{news.title}</h3>
                      <p className="text-xs text-slate-400 mt-3 leading-relaxed">{news.desc}</p>
                    </div>
                    <button onClick={() => setActiveTab('research')} className="mt-6 text-xs text-cyan-400 font-bold flex items-center space-x-1 hover:underline cursor-pointer">
                      <span>Read Publication</span>
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>

          </div>
        )}


        {/* ==================== PAGE 2: ABOUT PAGE ==================== */}
        {activeTab === 'about' && (
          <div className="space-y-16">
            
            {/* Mission & Vision Header */}
            <div className="text-center max-w-3xl mx-auto space-y-4">
              <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase">Who We Are</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Engineering The Future of Bio-Kinematics</h1>
              <p className="text-slate-400 font-light leading-relaxed">
                At Lifetrace Metrics (LI) Pvt. Limited, we are dedicated to converting complex human mechanics into structured, real-world data points. Through high-frequency AI, machine learning, and hardware telemetry integrations, we protect patients, workers, and drivers.
              </p>
            </div>

            {/* Mission / Vision Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              <div className="p-8 rounded-2xl border border-cyan-500/20 bg-cyan-950/10 glass-panel space-y-4">
                <div className="w-12 h-12 rounded-xl bg-cyan-500/10 flex items-center justify-center">
                  <Shield className="w-6 h-6 text-cyan-400" />
                </div>
                <h3 className="text-2xl font-bold font-outfit text-white">Our Mission</h3>
                <p className="text-sm text-slate-300 leading-relaxed">
                  To establish non-invasive, high-precision automated movement diagnostics across healthcare environments and industrial fields, guaranteeing clinical safety, minimizing catastrophic falls, and preserving active lives.
                </p>
              </div>

              <div className="p-8 rounded-2xl border border-purple-500/20 bg-purple-950/10 glass-panel space-y-4">
                <div className="w-12 h-12 rounded-xl bg-purple-500/10 flex items-center justify-center">
                  <Cpu className="w-6 h-6 text-purple-400" />
                </div>
                <h3 className="text-2xl font-bold font-outfit text-white">Our Vision</h3>
                <p className="text-sm text-slate-300 leading-relaxed">
                  To serve as the global algorithmic engine behind human behavioral monitoring, blending IoT wearables and visual AI nodes into an absolute ecosystem of proactive health warnings and smart kinetics.
                </p>
              </div>
            </div>

            {/* CORPORATE TIMELINE */}
            <div className="space-y-12">
              <div className="text-center">
                <h2 className="text-3xl font-bold font-outfit text-white">Our Innovation Timeline</h2>
                <p className="text-slate-400 mt-2">Charting our milestones from exploratory R&D labs to global medical integrations.</p>
              </div>

              <div className="relative border-l border-white/10 max-w-3xl mx-auto pl-8 space-y-12">
                {[
                  { year: '2023', title: 'Exploratory Foundation & Seed R&D', desc: 'Formed Lifetrace Metrics in Bengaluru, India. Conducted baseline studies on CNN temporal algorithms.' },
                  { year: '2024', title: 'Clinical Validation & Wearable Integration', desc: 'Integrated passive IMU telemetry streams with real-time video analytics to decrease false alerts by 82%.' },
                  { year: '2025', title: 'Enterprise Healthcare API Launch', desc: 'Rolled out secure, HIPAA-compliant patient monitoring APIs and active surveillance drivers to smart clinical institutions.' },
                  { year: '2026 (Now)', title: 'MediaPipe-HAR-V3.4 Model Suite', desc: 'Leveraged concurrent OpenCV parsing and deep recurrent pipelines, delivering unified spatial and temporal behavioral metrics.' },
                  { year: '2027 (Future)', title: 'Decentralized Edge AI Hardware Integration', desc: 'Integrating directly onto custom low-power IoT microchips, allowing on-device behavior classifications with 0.8W power draws.' }
                ].map((milestone, idx) => (
                  <div key={idx} className="relative">
                    <span className="absolute -left-12 top-1.5 w-8 h-8 rounded-full bg-cyan-500/15 border border-cyan-400 flex items-center justify-center text-[10px] font-bold text-cyan-300 font-mono">
                      {milestone.year.split(' ')[0]}
                    </span>
                    <h3 className="text-lg font-bold text-white font-outfit">{milestone.title}</h3>
                    <p className="text-sm text-slate-400 mt-2 leading-relaxed">{milestone.desc}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* TEAM EXPERTISE */}
            <div className="space-y-10">
              <div className="text-center">
                <h2 className="text-3xl font-bold font-outfit text-white">Our R&D Leadership</h2>
                <p className="text-slate-400 mt-2">Pioneering scientists and engineers committed to smart activity recognition.</p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
                {[
                  { name: 'Dr. Logith T.', role: 'Chief Architect & Director', specialty: 'Spatial Machine Learning', init: 'LT' },
                ].map((member, idx) => (
                  <div key={idx} className="p-6 rounded-xl border border-white/5 bg-white/2 hover:border-cyan-500/25 transition-all text-center group">
                    <div className="w-16 h-16 rounded-full bg-gradient-to-tr from-cyan-500 to-purple-600 p-0.5 mx-auto mb-4 group-hover:scale-105 transition-all">
                      <div className="w-full h-full rounded-full bg-[#030014] flex items-center justify-center font-bold text-cyan-300 font-outfit">
                        {member.init}
                      </div>
                    </div>
                    <h3 className="text-base font-bold text-white font-outfit">{member.name}</h3>
                    <p className="text-xs text-cyan-400 font-semibold">{member.role}</p>
                    <p className="text-[10px] text-slate-400 mt-2 italic">{member.specialty}</p>
                  </div>
                ))}
              </div>
            </div>

          </div>
        )}


        {/* ==================== PAGE 3: HAR SOLUTIONS PAGE ==================== */}
        {activeTab === 'solutions' && (
          <div className="space-y-16">
            
            <div className="text-center max-w-2xl mx-auto space-y-4">
              <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase">Enterprise Solutions</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Algorithmic Behavioral Tracking</h1>
              <p className="text-slate-400">High-fidelity classification modules ready for clinical, industrial, and civilian deployments.</p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              {[
                { 
                  title: 'Walking Detection', 
                  confidence: 99.2, 
                  act: 'walking', 
                  desc: 'Evaluates baseline spatial stride length, pacing telemetry, and side-to-side skeletal oscillations to catalog daily mobility.',
                  icon: Activity, 
                  color: 'border-cyan-500/20 text-cyan-400' 
                },
                { 
                  title: 'Running Detection', 
                  confidence: 98.9, 
                  act: 'running', 
                  desc: 'High-frequency kinetic tracking monitoring rapid impact patterns and dynamic airborne pose phases for performance telemetry.',
                  icon: TrendingUp, 
                  color: 'border-indigo-500/20 text-indigo-400' 
                },
                { 
                  title: 'Fall Detection', 
                  confidence: 99.4, 
                  act: 'falling', 
                  desc: 'Identifies sudden deceleration anomalies and coordinate collapses, instantly dispatching critical healthcare alerts.',
                  icon: AlertTriangle, 
                  color: 'border-red-500/25 text-red-400' 
                },
                { 
                  title: 'Sleep Monitoring', 
                  confidence: 97.8, 
                  act: 'sleeping', 
                  desc: 'Non-invasive pose logs tracking nocturnal movement sequences to assess respiration markers and sleep stages.',
                  icon: Heart, 
                  color: 'border-pink-500/20 text-pink-400' 
                },
                { 
                  title: 'Driver Fatigue Detection', 
                  confidence: 96.5, 
                  act: 'sitting', 
                  desc: 'Monitors micro-movements, heavy shoulder leaning, and head slumps to deploy real-time automotive safety alerts.',
                  icon: Eye, 
                  color: 'border-amber-500/20 text-amber-400' 
                },
                { 
                  title: 'Fitness Tracking', 
                  confidence: 98.2, 
                  act: 'jumping', 
                  desc: 'Quantifies exercise intensity, reps, form precision, and specific aerobic variations using mobile and camera feeds.',
                  icon: Sliders, 
                  color: 'border-emerald-500/20 text-emerald-400' 
                },
                { 
                  title: 'Smart Surveillance', 
                  confidence: 95.9, 
                  act: 'walking', 
                  desc: 'Automates security alerts in active spaces by separating standard human patterns from rapid evasive actions.',
                  icon: Shield, 
                  color: 'border-purple-500/20 text-purple-400' 
                },
                { 
                  title: 'Elderly Care Monitoring', 
                  confidence: 99.1, 
                  act: 'sleeping', 
                  desc: 'Passive smart home activity analysis tracking wake times, gait decay, and potential safety alerts around the clock.',
                  icon: Users, 
                  color: 'border-blue-500/20 text-blue-400' 
                }
              ].map((solution, idx) => (
                <div key={idx} className={`p-6 rounded-2xl border bg-white/2 hover:bg-white/5 transition-all flex flex-col justify-between glass-card ${solution.color}`}>
                  <div>
                    <div className="flex justify-between items-start mb-4">
                      <div className="w-10 h-10 rounded-lg bg-white/5 flex items-center justify-center">
                        <solution.icon className="w-5.5 h-5.5" />
                      </div>
                      <span className="text-xs font-mono font-bold bg-white/5 px-2 py-0.5 rounded text-white">
                        {solution.confidence}% Conf
                      </span>
                    </div>
                    <h3 className="text-lg font-bold text-white font-outfit">{solution.title}</h3>
                    <p className="text-xs text-slate-400 mt-2 leading-relaxed">{solution.desc}</p>
                  </div>
                  
                  <div className="mt-6 pt-4 border-t border-white/5">
                    <button 
                      onClick={() => {
                        setActiveTab('live');
                        triggerSimulationPrediction(solution.act);
                      }}
                      className="w-full py-2 rounded-lg bg-white/5 hover:bg-cyan-500 hover:text-slate-950 font-semibold text-xs transition-all flex items-center justify-center space-x-1 cursor-pointer"
                    >
                      <span>Simulate Analytics</span>
                      <ArrowRight className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              ))}
            </div>

          </div>
        )}


        {/* ==================== PAGE 4: LIVE ACTIVITY DETECTION ==================== */}
        {activeTab === 'live' && (
          <div className="space-y-8">
            
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center border-b border-white/10 pb-6">
              <div>
                <h1 className="text-3xl font-extrabold font-outfit text-white">Live Activity Recognition Console</h1>
                <p className="text-sm text-slate-400 mt-1">Connect your local hardware sensor stream or engage our custom interactive skeletal physics engine.</p>
              </div>
              
              {/* Webcam vs Simulation Mode Toggle */}
              <div className="mt-4 md:mt-0 flex items-center bg-white/5 p-1.5 rounded-xl border border-white/5">
                <button
                  onClick={() => {
                    setUseWebcam(false);
                    addNotification('info', 'Switched to high-fidelity physics simulator.');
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
                    addNotification('info', 'Requesting webcam streams...');
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer transition-all flex items-center space-x-1.5 ${
                    useWebcam 
                      ? 'bg-cyan-500 text-slate-950 shadow-[0_0_8px_rgba(6,182,212,0.3)]' 
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Webcam Stream</span>
                  {useWebcam && (
                    <span className="flex h-2 w-2 ml-1">
                      <span className="animate-ping absolute inline-flex h-2 w-2 rounded-full bg-red-400 opacity-75"></span>
                      <span className="relative inline-flex rounded-full h-2 w-2 bg-red-500"></span>
                    </span>
                  )}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Left Column: Streaming Canvas & Telemetry Controls */}
              <div className="lg:col-span-8 space-y-6">
                
                {/* Main Streaming Canvas Screen */}
                <div className="rounded-2xl border border-white/10 overflow-hidden bg-[#05021a] relative shadow-2xl scanline-container aspect-video">
                  
                  {/* Video Element for Webcam Capture */}
                  <video 
                    ref={videoRef} 
                    className="hidden" 
                    playsInline 
                    muted 
                    width={640} 
                    height={480} 
                  />
                  
                  {/* High Quality Canvas rendering */}
                  <canvas 
                    ref={canvasRef} 
                    width={640} 
                    height={480} 
                    className="w-full h-full object-contain"
                  />

                  {/* Absolute HUD details layered on top */}
                  <div className="absolute top-4 left-4 right-4 flex justify-between items-start pointer-events-none">
                    <span className="px-2 py-1 rounded bg-[#030014]/80 text-[10px] font-mono font-bold text-cyan-400 border border-cyan-500/35">
                      {useWebcam ? 'LIVE CAMERA CAPTURE' : '3D SKELETAL SIMULATOR'}
                    </span>
                    
                    <div className="flex flex-col items-end space-y-1">
                      <span className="px-2 py-1 rounded bg-[#030014]/80 text-[10px] font-mono font-bold text-purple-400 border border-purple-500/35 uppercase">
                        ACTIVITY: {currentActivity}
                      </span>
                      <span className="text-[10px] text-slate-400 bg-[#030014]/60 px-1 rounded mt-1">
                        CONFIDENCE: {confidenceScore.toFixed(2)}%
                      </span>
                    </div>
                  </div>

                  {/* 🔴 Webcam OFF Button — visible only when webcam is active */}
                  {useWebcam && (
                    <div className="absolute bottom-4 left-1/2 -translate-x-1/2 pointer-events-auto">
                      <button
                        onClick={() => {
                          setUseWebcam(false);
                          stopWebcam();
                          addNotification('info', 'Webcam turned off. Switched to Physics Simulator.');
                        }}
                        className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-red-600/90 hover:bg-red-500 border border-red-400/60 text-white text-xs font-bold shadow-[0_0_20px_rgba(239,68,68,0.5)] hover:shadow-[0_0_30px_rgba(239,68,68,0.7)] transition-all duration-200 cursor-pointer backdrop-blur-sm"
                      >
                        <span className="flex h-2.5 w-2.5 relative">
                          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-200 opacity-75"></span>
                          <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-white"></span>
                        </span>
                        <span>🔴 TURN OFF CAMERA</span>
                      </button>
                    </div>
                  )}

                  {/* Scan overlay grid indicators */}
                  <div className="absolute bottom-4 left-4 text-[9px] font-mono text-cyan-400/50">
                    LATENCY: 12.4ms | SAMPLING: 60Hz | PORT: USB-COM0
                  </div>
                </div>

                {/* Simulated activity controllers */}
                <div className="p-6 rounded-2xl border border-white/10 bg-white/2 space-y-4">
                  <div>
                    <h3 className="text-lg font-bold font-outfit text-white">Dynamic Kinematic Controls</h3>
                    <p className="text-xs text-slate-400 mt-0.5">Toggle different activity types to witness the deep spatial coordinate recalculations.</p>
                  </div>
                  
                  <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
                    {[
                      { act: 'walking', label: '🚶 Walking' },
                      { act: 'running', label: '🏃 Running' },
                      { act: 'sitting', label: '🪑 Sitting' },
                      { act: 'standing', label: '🧍 Standing' },
                      { act: 'jumping', label: '🦘 Jumping' },
                      { act: 'sleeping', label: '🛌 Sleeping' },
                      { act: 'falling', label: '⚠️ Falling' }
                    ].map((item) => (
                      <button
                        key={item.act}
                        onClick={() => triggerSimulationPrediction(item.act)}
                        className={`py-3.5 px-2 rounded-xl text-xs font-bold cursor-pointer transition-all flex flex-col items-center justify-center space-y-1.5 ${
                          currentActivity === item.act 
                            ? 'bg-gradient-to-tr from-cyan-500 to-purple-600 text-white font-extrabold shadow-lg shadow-cyan-500/20' 
                            : 'bg-white/5 border border-white/5 text-slate-300 hover:bg-white/10'
                        }`}
                      >
                        <span className="text-lg">{item.label.split(' ')[0]}</span>
                        <span className="uppercase text-[9px] tracking-wider">{item.label.split(' ')[1]}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Right Column: AI Confidence Meter & Real-time Logs */}
              <div className="lg:col-span-4 space-y-6">
                
                {/* Tracking Status Card */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-4">
                  <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Target Analytics Telemetry</h3>
                  
                  <div className="space-y-4">
                    
                    {/* Confidence Progress Meter */}
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-semibold">
                        <span className="text-slate-400">Deep Model Confidence</span>
                        <span className="text-cyan-400 font-mono">{confidenceScore.toFixed(1)}%</span>
                      </div>
                      <div className="h-2 w-full bg-white/5 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-gradient-to-r from-cyan-500 to-purple-500 transition-all duration-500" 
                          style={{ width: `${confidenceScore}%` }}
                        />
                      </div>
                    </div>

                    {/* Sensory Heatmap Strength */}
                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs font-semibold">
                        <span className="text-slate-400">Sensory Heatmap Density</span>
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
                      <span className="text-xs text-slate-400">Estimation Tracker Status</span>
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
                        {isTracking ? (
                          <>
                            <Square className="w-3 h-3 fill-current" />
                            <span>Pause Capture</span>
                          </>
                        ) : (
                          <>
                            <Play className="w-3 h-3 fill-current" />
                            <span>Resume Tracking</span>
                          </>
                        )}
                      </button>
                    </div>

                  </div>
                </div>

                {/* ⏺️ Telemetry Session Recording Card */}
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
                    Record live activity predictions, heatmaps, confidence ratings, and latency streams to compile custom research datasets.
                  </p>

                  <div className="grid grid-cols-2 gap-3">
                    <button
                      onClick={() => {
                        if (recordingActive) {
                          setRecordingActive(false);
                        } else {
                          setRecordedLogs([]);
                          setRecordingActive(true);
                        }
                      }}
                      className={`py-2 px-3 rounded-lg text-xs font-bold transition-all cursor-pointer flex items-center justify-center space-x-1.5 ${
                        recordingActive
                          ? 'bg-red-500/10 border border-red-500/30 text-red-400 hover:bg-red-500/20'
                          : 'bg-cyan-500 text-slate-950 hover:bg-cyan-400 font-bold'
                      }`}
                    >
                      {recordingActive ? (
                        <>
                          <Square className="w-3.5 h-3.5 fill-current" />
                          <span>Stop Rec ({recordedLogs.length})</span>
                        </>
                      ) : (
                        <>
                          <span className="w-2.5 h-2.5 rounded-full bg-slate-950 animate-pulse inline-block" />
                          <span>Start Record</span>
                        </>
                      )}
                    </button>

                    <button
                      disabled={recordedLogs.length === 0}
                      onClick={() => setRecordedLogs([])}
                      className="py-2 px-3 rounded-lg text-xs font-bold bg-white/5 border border-white/10 hover:border-red-500/30 hover:text-red-400 disabled:opacity-40 disabled:hover:border-white/10 disabled:hover:text-slate-400 transition-all cursor-pointer"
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
                          className="py-1.5 rounded bg-cyan-950/30 border border-cyan-500/20 hover:border-cyan-500/50 text-cyan-300 font-mono text-[10px] font-bold transition-all cursor-pointer flex items-center justify-center space-x-1"
                        >
                          <FileText className="w-3 h-3" />
                          <span>Export CSV</span>
                        </button>
                        <button
                          onClick={exportSessionJSON}
                          className="py-1.5 rounded bg-purple-950/30 border border-purple-500/20 hover:border-purple-500/50 text-purple-300 font-mono text-[10px] font-bold transition-all cursor-pointer flex items-center justify-center space-x-1"
                        >
                          <Database className="w-3 h-3" />
                          <span>Export JSON</span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Prediction History Table */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl flex-1 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between mb-4 pb-2 border-b border-white/5">
                      <h3 className="text-sm font-bold font-outfit text-white uppercase tracking-wider">Local History Log</h3>
                      <button 
                        onClick={() => {
                          setTrackingLogs(DEFAULT_LOGS);
                          addNotification('info', 'Console logs cleared.');
                        }}
                        className="text-[10px] text-cyan-400 font-semibold cursor-pointer hover:underline flex items-center space-x-1"
                      >
                        <RefreshCw className="w-2.5 h-2.5" />
                        <span>Reset Log</span>
                      </button>
                    </div>

                    <div className="space-y-2.5 max-h-[220px] overflow-y-auto">
                      {trackingLogs.map((log) => (
                        <div key={log.id} className="flex justify-between items-center text-xs bg-white/2 p-2.5 rounded border border-white/5">
                          <div className="space-y-0.5">
                            <span className="text-[10px] font-mono text-slate-500 block">{log.time}</span>
                            <span className="font-semibold text-white uppercase tracking-wide">{log.activity}</span>
                          </div>
                          <div className="text-right">
                            <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded block ${
                              log.status.includes('CRITICAL') ? 'bg-red-500/15 text-red-400 border border-red-500/30' :
                              log.status.includes('Warning') ? 'bg-amber-500/15 text-amber-400 border border-amber-500/30' :
                              'bg-green-500/15 text-green-400 border border-green-500/30'
                            }`}>
                              {log.status}
                            </span>
                            <span className="text-[10px] font-mono text-slate-400 mt-1 block">Conf: {log.confidence}%</span>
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


        {/* ==================== PAGE 5: AI DASHBOARD PAGE ==================== */}
        {activeTab === 'dashboard' && (
          <div className="space-y-8">
            
            {/* Summary Cards Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
              {[
                { title: 'Connected Node Sensors', value: '148 / 150', sub: 'Optimal State', icon: Cpu, color: 'text-cyan-400' },
                { title: 'Calorie Burned Average', value: '682 kcal', sub: '+12% vs Yesterday', icon: Heart, color: 'text-pink-400' },
                { title: 'Prediction Core Accuracy', value: '99.4%', sub: 'Based on 1.4M points', icon: Cpu, color: 'text-purple-400' },
                { title: 'Global Patient Telemetries', value: '1,482 active', sub: 'No critical hazards', icon: Users, color: 'text-blue-400' }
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
              
              {/* Weekly Activity Trends Chart */}
              <div className="lg:col-span-8 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-6">
                <div className="flex justify-between items-center pb-2 border-b border-white/5">
                  <div>
                    <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Weekly Activity Metrics (Hours)</h3>
                    <p className="text-xs text-slate-400">Visualizes physical activity duration cycles parsed across different subjects.</p>
                  </div>
                </div>
                
                <div className="h-[320px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={weeklyActivityData}>
                      <defs>
                        <linearGradient id="colorWalk" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.4}/>
                          <stop offset="95%" stopColor="#06b6d4" stopOpacity={0}/>
                        </linearGradient>
                        <linearGradient id="colorRun" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4}/>
                          <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                        </linearGradient>
                        <linearGradient id="colorSit" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.4}/>
                          <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0}/>
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="name" stroke="#64748b" style={{ fontSize: 11 }} />
                      <YAxis stroke="#64748b" style={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0d0929', border: '1px solid rgba(255,255,255,0.1)' }} />
                      <Legend style={{ fontSize: 12 }} />
                      <Area type="monotone" dataKey="Walking" stroke="#06b6d4" fillOpacity={1} fill="url(#colorWalk)" />
                      <Area type="monotone" dataKey="Running" stroke="#3b82f6" fillOpacity={1} fill="url(#colorRun)" />
                      <Area type="monotone" dataKey="Sitting" stroke="#8b5cf6" fillOpacity={1} fill="url(#colorSit)" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Activity Distribution Doughnut Chart */}
              <div className="lg:col-span-4 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl flex flex-col justify-between">
                <div>
                  <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider mb-6">Activity Share</h3>
                  <div className="h-[220px] w-full flex items-center justify-center">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={distributionData}
                          cx="50%"
                          cy="50%"
                          innerRadius={60}
                          outerRadius={80}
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

          </div>
        )}


        {/* ==================== PAGE 6: RESEARCH & TECHNOLOGY PAGE ==================== */}
        {activeTab === 'research' && (
          <div className="space-y-16">
            
            <div className="text-center max-w-3xl mx-auto space-y-4">
              <span className="text-xs font-bold text-purple-400 tracking-[0.2em] uppercase">R&D Publications</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Algorithmic Architectures</h1>
              <p className="text-slate-400">Exploring the deep neural networks and sensor processing pipelines that power Lifetrace.</p>
            </div>

            {/* Model performance graph comparison */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/50 backdrop-blur-xl space-y-6">
              <div>
                <h3 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">Model Accuracy Comparison (%)</h3>
                <p className="text-xs text-slate-400 mt-1">Details performance scores between CNN, LSTM, and our unified CNN-LSTM sequential models.</p>
              </div>

              <div className="h-[340px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelPerformanceData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="name" stroke="#64748b" style={{ fontSize: 11 }} />
                    <YAxis domain={[90, 100]} stroke="#64748b" style={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0d0929', border: '1px solid rgba(255,255,255,0.1)' }} />
                    <Legend />
                    <Bar dataKey="CNN" fill="rgba(6, 182, 212, 0.45)" stroke="#06b6d4" strokeWidth={1} />
                    <Bar dataKey="LSTM" fill="rgba(139, 92, 246, 0.45)" stroke="#8b5cf6" strokeWidth={1} />
                    <Bar dataKey="CNN-LSTM" fill="rgba(236, 72, 153, 0.7)" stroke="#ec4899" strokeWidth={1.5} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* PIPELINE ARCHITECTURE SVG FLOW DIAGRAM */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#05021a] space-y-8">
              <div className="text-center space-y-2">
                <h3 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">AI Processing Pipeline</h3>
                <p className="text-xs text-slate-400">A detailed breakdown of spatial visual coordinate extractions combined with sequential LSTM arrays.</p>
              </div>

              {/* Elegant SVG flowchart */}
              <div className="w-full overflow-x-auto py-4">
                <div className="min-w-[700px] flex items-center justify-between px-6">
                  
                  {/* Step 1 */}
                  <div className="w-[140px] p-4 rounded-xl border border-cyan-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-cyan-400 uppercase tracking-wider block font-mono">Step 1</span>
                    <Camera className="w-6 h-6 text-cyan-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">Video Input</h4>
                    <p className="text-[10px] text-slate-400">Passive Camera / IMU Sensors</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 2 */}
                  <div className="w-[140px] p-4 rounded-xl border border-cyan-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-cyan-400 uppercase tracking-wider block font-mono">Step 2</span>
                    <Cpu className="w-6 h-6 text-cyan-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">OpenCV Extract</h4>
                    <p className="text-[10px] text-slate-400">Frame Decoupling & Keypoint Meshes</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 3 */}
                  <div className="w-[140px] p-4 rounded-xl border border-purple-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-purple-400 uppercase tracking-wider block font-mono">Step 3</span>
                    <Eye className="w-6 h-6 text-purple-400 mx-auto animate-pulse" />
                    <h4 className="text-xs font-bold text-white uppercase">CNN Layers</h4>
                    <p className="text-[10px] text-slate-400">Deep Spatial Vector Encoding</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 4 */}
                  <div className="w-[140px] p-4 rounded-xl border border-purple-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-purple-400 uppercase tracking-wider block font-mono">Step 4</span>
                    <Layers className="w-6 h-6 text-purple-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">LSTM Sequence</h4>
                    <p className="text-[10px] text-slate-400">Temporal Dynamic Evaluation</p>
                  </div>

                  <ArrowRight className="w-5 h-5 text-slate-600 shrink-0" />

                  {/* Step 5 */}
                  <div className="w-[140px] p-4 rounded-xl border border-pink-500/30 bg-[#0d0929] text-center space-y-2">
                    <span className="text-[9px] font-bold text-pink-400 uppercase tracking-wider block font-mono">Output</span>
                    <Check className="w-6 h-6 text-pink-400 mx-auto" />
                    <h4 className="text-xs font-bold text-white uppercase">HAR State</h4>
                    <p className="text-[10px] text-slate-400">99.4% Validated Actions</p>
                  </div>

                </div>
              </div>
            </div>

            {/* ==================== INTERACTIVE NEURAL NETWORK BUILDER ==================== */}
            <div className="p-8 rounded-3xl border border-white/10 bg-[#0d0929]/35 backdrop-blur-xl space-y-8">
              <div>
                <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase block">Deep Learning Laboratory</span>
                <h2 className="text-2xl font-extrabold font-outfit text-white">Interactive Neural Network Builder</h2>
                <p className="text-sm text-slate-400 mt-1">
                  Design a custom time-series CNN-LSTM architecture layer-by-layer, compile hyperparameters, and monitor live learning convergence.
                </p>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
                {/* Left Panel: Layers Architect */}
                <div className="lg:col-span-7 space-y-6">
                  <div className="bg-[#030014]/60 rounded-2xl p-6 border border-white/5 space-y-4">
                    <span className="text-xs font-bold text-slate-300 block uppercase font-mono border-b border-white/5 pb-2">Sequential Layer Stack</span>
                    
                    <div className="space-y-2.5 max-h-[380px] overflow-y-auto pr-1">
                      {/* Input Mesh Node */}
                      <div className="flex items-center justify-between p-3 rounded-lg bg-cyan-950/20 border border-cyan-500/20 text-xs">
                        <div className="flex items-center space-x-2.5">
                          <div className="w-7 h-7 rounded bg-cyan-500/10 flex items-center justify-center text-cyan-400 font-bold">IN</div>
                          <div>
                            <span className="font-bold text-white uppercase block">Input Vector Mesh</span>
                            <span className="text-[10px] text-slate-400 font-mono">17 skeletal keypoint sequences (X, Y, Conf)</span>
                          </div>
                        </div>
                        <span className="px-2 py-0.5 rounded bg-cyan-950/40 text-cyan-300 text-[9px] font-mono font-bold border border-cyan-500/20 uppercase">Immutable</span>
                      </div>

                      {/* Custom Layer Sequence */}
                      {customLayers.map((layer, idx) => (
                        <div key={layer.id} className="flex items-center justify-between p-3 rounded-lg bg-white/2 border border-white/5 hover:border-purple-500/20 text-xs transition-all">
                          <div className="flex items-center space-x-2.5">
                            <div className="w-7 h-7 rounded bg-purple-500/10 flex items-center justify-center text-purple-400 font-mono font-bold">L{idx+1}</div>
                            <div>
                              <span className="font-bold text-white uppercase block">{layer.type}</span>
                              <span className="text-[10px] text-slate-400 font-mono">
                                {layer.type === 'Conv2D' && `Filters: ${layer.filters} | Kernel: ${layer.kernelSize} | Act: ${layer.activation}`}
                                {layer.type === 'MaxPooling2D' && `Pool Size: ${layer.poolSize}`}
                                {layer.type === 'LSTM' && `Units: ${layer.units} | Dropout: ${layer.dropout}`}
                                {layer.type === 'Dense' && `Units: ${layer.units} | Act: ${layer.activation}`}
                                {layer.type === 'Flatten' && `Flatten multi-dimensional tensor arrays`}
                              </span>
                            </div>
                          </div>
                          {idx < customLayers.length - 1 ? (
                            <button
                              onClick={() => removeCustomLayer(layer.id)}
                              className="text-slate-500 hover:text-red-400 font-bold text-sm cursor-pointer p-1"
                              title="Delete layer"
                            >
                              ×
                            </button>
                          ) : (
                            <span className="px-2 py-0.5 rounded bg-purple-950/40 text-purple-300 text-[9px] font-mono font-bold border border-purple-500/20 uppercase">Output</span>
                          )}
                        </div>
                      ))}
                    </div>

                    {/* Add Layer Controls */}
                    <div className="pt-3 border-t border-white/5">
                      <span className="text-[10px] font-bold text-slate-400 block mb-2 uppercase tracking-wide">Insert Layer:</span>
                      <div className="flex flex-wrap gap-2">
                        {['Conv2D', 'MaxPooling2D', 'Flatten', 'LSTM', 'Dense'].map(t => (
                          <button
                            key={t}
                            disabled={trainingState === 'training'}
                            onClick={() => addCustomLayer(t)}
                            className="px-2.5 py-1.5 rounded bg-white/5 border border-white/5 hover:border-cyan-500/30 hover:bg-cyan-500/5 text-slate-300 hover:text-white text-[10px] font-semibold transition-all disabled:opacity-40 cursor-pointer"
                          >
                            + {t}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Hyperparameters Config */}
                  <div className="bg-[#030014]/60 rounded-2xl p-6 border border-white/5 grid grid-cols-2 sm:grid-cols-4 gap-4">
                    <div className="space-y-1.5">
                      <label className="text-[10px] font-bold text-slate-400 uppercase tracking-wide">Epochs Count</label>
                      <select
                        disabled={trainingState === 'training'}
                        value={epochsCount}
                        onChange={(e) => setEpochsCount(parseInt(e.target.value))}
                        className="w-full px-2.5 py-2 rounded bg-white/5 border border-white/10 text-white text-xs focus:outline-none focus:border-cyan-500"
                      >
                        {[10, 25, 50, 100].map(e => (
                          <option key={e} value={e} className="bg-[#030014]">{e} Epochs</option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-[10px] font-bold text-slate-400 uppercase tracking-wide">Learning Rate</label>
                      <select
                        disabled={trainingState === 'training'}
                        value={learningRate}
                        onChange={(e) => setLearningRate(parseFloat(e.target.value))}
                        className="w-full px-2.5 py-2 rounded bg-white/5 border border-white/10 text-white text-xs focus:outline-none focus:border-cyan-500"
                      >
                        {[0.1, 0.01, 0.001, 0.0001].map(lr => (
                          <option key={lr} value={lr} className="bg-[#030014]">{lr}</option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-[10px] font-bold text-slate-400 uppercase tracking-wide">Batch Size</label>
                      <select
                        disabled={trainingState === 'training'}
                        value={batchSize}
                        onChange={(e) => setBatchSize(parseInt(e.target.value))}
                        className="w-full px-2.5 py-2 rounded bg-white/5 border border-white/10 text-white text-xs focus:outline-none focus:border-cyan-500"
                      >
                        {[16, 32, 64, 128].map(bs => (
                          <option key={bs} value={bs} className="bg-[#030014]">{bs}</option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-[10px] font-bold text-slate-400 uppercase tracking-wide">Optimizer</label>
                      <select
                        disabled={trainingState === 'training'}
                        value={optimizer}
                        onChange={(e) => setOptimizer(e.target.value)}
                        className="w-full px-2.5 py-2 rounded bg-white/5 border border-white/10 text-white text-xs focus:outline-none focus:border-cyan-500"
                      >
                        {['Adam', 'SGD', 'RMSprop'].map(opt => (
                          <option key={opt} value={opt} className="bg-[#030014]">{opt}</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <button
                    disabled={trainingState === 'training'}
                    onClick={runCustomTraining}
                    className="w-full py-4 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-sm shadow-lg shadow-cyan-500/10 disabled:opacity-40 transition-all cursor-pointer flex items-center justify-center space-x-2"
                  >
                    <span>🚀 Compile & Train Architecture</span>
                  </button>
                </div>

                {/* Right Panel: Convergence Dashboard */}
                <div className="lg:col-span-5 flex flex-col justify-between space-y-6">
                  {trainingState === 'idle' ? (
                    <div className="bg-[#030014]/60 rounded-2xl p-8 border border-white/5 flex-1 flex flex-col items-center justify-center text-center space-y-4 min-h-[300px]">
                      <div className="w-12 h-12 rounded-full border border-dashed border-cyan-500/35 flex items-center justify-center text-cyan-400 animate-[spin_10s_linear_infinite]">
                        <Terminal className="w-5 h-5" />
                      </div>
                      <h4 className="text-sm font-bold text-white font-outfit">Model Engine Standby</h4>
                      <p className="text-xs text-slate-500 max-w-xs leading-relaxed">
                        Customize your deep layer stacking configuration on the left and trigger compilation to initiate the real-time learning simulator.
                      </p>
                    </div>
                  ) : (
                    <div className="bg-[#030014]/60 rounded-2xl p-6 border border-white/5 flex-1 flex flex-col justify-between space-y-6">
                      
                      {/* Convergence Plots */}
                      <div className="space-y-4 flex-1">
                        <div className="flex justify-between items-center pb-2 border-b border-white/5">
                          <span className="text-xs font-bold text-slate-300 uppercase font-mono">Live Learning Curves</span>
                          <span className="text-[10px] text-cyan-400 font-bold font-mono">
                            {trainingState === 'training' ? `EPOCH ${currentEpoch}/${epochsCount} IN PROGRESS` : 'TRAINING COMPLETE'}
                          </span>
                        </div>

                        <div className="h-[200px] w-full mt-2">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={trainingHistory}>
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.03)" />
                              <XAxis dataKey="epoch" stroke="#64748b" style={{ fontSize: 9 }} />
                              <YAxis stroke="#64748b" style={{ fontSize: 9 }} />
                              <Tooltip contentStyle={{ backgroundColor: '#0d0929', border: '1px solid rgba(255,255,255,0.1)', fontSize: 10 }} />
                              <Legend style={{ fontSize: 10 }} />
                              <Line type="monotone" dataKey="accuracy" name="Train Acc (%)" stroke="#06b6d4" strokeWidth={1.5} dot={false} />
                              <Line type="monotone" dataKey="val_accuracy" name="Val Acc (%)" stroke="#ec4899" strokeWidth={1.5} dot={false} />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                      {/* Epoch Terminal Logs */}
                      <div className="space-y-2.5">
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wide block">Console Training Logs:</span>
                        <div className="h-[140px] bg-[#030014] border border-white/5 rounded-lg p-3 font-mono text-[9px] text-slate-300 overflow-y-auto space-y-1">
                          {epochLogs.map((log, index) => (
                            <div key={index} className="leading-relaxed">
                              <span className="text-cyan-500 font-bold">~ lifetrace_ai$</span> {log}
                            </div>
                          ))}
                        </div>
                      </div>

                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* TECHNICAL DEEP DIVE CODE BLOCK */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Code Snippet */}
              <div className="lg:col-span-7 p-6 rounded-2xl border border-white/10 bg-[#05021a] flex flex-col justify-between">
                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <span className="text-xs font-bold text-cyan-400 font-mono">model_architecture.py</span>
                    <span className="text-[10px] text-slate-500 font-semibold uppercase">TensorFlow Keras</span>
                  </div>
                  <pre className="text-xs text-slate-300 font-mono overflow-x-auto p-4 rounded bg-[#030014]/60 border border-white/5 max-h-[300px]">
{`import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, LSTM, Dense, TimeDistributed, Flatten

def create_cnn_lstm_har_model(input_shape, num_classes):
    # Unified CNN-LSTM Sequential Architecture
    model = Sequential()
    
    # 2D CNN layers for spatial feature extractions
    model.add(TimeDistributed(Conv2D(32, (3, 3), activation='relu'), input_shape=input_shape))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Flatten()))
    
    # LSTM Layers for temporal dynamic classifications
    model.add(LSTM(64, return_sequences=False))
    
    # Dense classification projection
    model.add(Dense(32, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model
`}
                  </pre>
                </div>
              </div>

              {/* Research Publications */}
              <div className="lg:col-span-5 p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl flex flex-col justify-between">
                <div className="space-y-4">
                  <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Research Whitepapers</h3>
                  <div className="space-y-4">
                    {[
                      { title: 'Concurrent CNN-LSTM Gait Deciphering Suite', auth: 'Logith T.', cite: 'IEEE Bio-Sensors 2025' }
                    ].map((paper, idx) => (
                      <div key={idx} className="bg-white/2 p-4 rounded border border-white/5 space-y-1 hover:border-cyan-500/20 transition-all cursor-pointer">
                        <span className="text-[10px] font-bold text-cyan-400 font-mono">{paper.cite}</span>
                        <h4 className="text-sm font-bold text-white leading-snug">{paper.title}</h4>
                        <p className="text-xs text-slate-400 mt-1">Authors: {paper.auth}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

            </div>

          </div>
        )}


        {/* ==================== PAGE 7: CONTACT PAGE ==================== */}
        {activeTab === 'contact' && (
          <div className="space-y-16">
            
            <div className="text-center max-w-2xl mx-auto space-y-4">
              <span className="text-xs font-bold text-cyan-400 tracking-[0.2em] uppercase">Corporate Desk</span>
              <h1 className="text-4xl md:text-5xl font-extrabold font-outfit text-white">Partner with Lifetrace</h1>
              <p className="text-slate-400">Establish NDAs, licensing consultations, or launch specific clinical trials.</p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Left: Contact Form */}
              <div className="lg:col-span-7 p-8 rounded-3xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-6">
                <h3 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">Submit Enterprise Inquiry</h3>
                
                <form className="space-y-4" onSubmit={(e) => {
                  e.preventDefault();
                  addNotification('info', 'Enterprise Inquiry submitted successfully.');
                  alert('Thank you for contacting Lifetrace Metrics. A medical engineering coordinator will respond within 4 business hours.');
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
                      <label className="text-xs font-semibold text-slate-400">Corporate Email</label>
                      <input 
                        type="email" 
                        required
                        className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                        placeholder="john@hospital.org"
                      />
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Organization / Health System</label>
                    <input 
                      type="text" 
                      required
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                      placeholder="Saint Luke Clinic Network"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Target Clinical/Industrial Requirement</label>
                    <select 
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-slate-300 text-sm"
                    >
                      <option className="bg-[#030014] text-white">Elderly Safety fall alert systems</option>
                      <option className="bg-[#030014] text-white">Driver Fatigue vehicle monitoring</option>
                      <option className="bg-[#030014] text-white">Standard HAR SDK & model licensing</option>
                      <option className="bg-[#030014] text-white">Exploratory Collaborative R&D trial</option>
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <label className="text-xs font-semibold text-slate-400">Inquiry Brief</label>
                    <textarea 
                      rows={4}
                      required
                      className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                      placeholder="State specific integration formats, active scale size, or diagnostic guidelines..."
                    />
                  </div>

                  <button 
                    type="submit"
                    className="w-full py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 hover:from-cyan-400 hover:to-purple-500 text-white font-bold text-sm shadow-lg shadow-cyan-500/10 transition-all cursor-pointer"
                  >
                    Transmit Secure Request
                  </button>
                </form>
              </div>

              {/* Right: Map & Direct Details */}
              <div className="lg:col-span-5 flex flex-col justify-between space-y-6">
                
                {/* Visual Direct details */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#0d0929]/40 backdrop-blur-xl space-y-6">
                  <h3 className="text-base font-bold font-outfit text-white uppercase tracking-wider">Primary R&D Hub</h3>
                  
                  <div className="space-y-4">
                    <div className="flex items-start space-x-3.5 text-sm">
                      <MapPin className="w-5 h-5 text-cyan-400 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-bold text-white block">Lifetrace Metrics HQ (Logith's Office)</span>
                        <p className="text-xs text-slate-400">
                          No. 14, Sanjai Nagar, <br />
                          1st Cross, Near Karur Polytechnic, <br />
                          Karur - 639002
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center space-x-3.5 text-sm">
                      <Mail className="w-5 h-5 text-cyan-400 shrink-0" />
                      <div>
                        <span className="font-bold text-white block">Engineering Lead (Logith)</span>
                        <p className="text-xs text-cyan-400">logiththiru@gmail.com</p>
                      </div>
                    </div>

                    <div className="flex items-center space-x-3.5 text-sm">
  
                    </div>
                  </div>
                </div>

                {/* Metropolitan SVG Map */}
                <div className="p-6 rounded-2xl border border-white/10 bg-[#05021a] flex-1 flex flex-col items-center justify-center relative overflow-hidden aspect-square">
                  <div className="absolute top-4 left-4 text-[9px] font-mono text-cyan-400/50 uppercase">Satellite Mapping Active</div>
                  
                  {/* Cyber map representation */}
                  <svg viewBox="0 0 100 100" className="w-[80%] h-[80%] opacity-85">
                    {/* Grid streets */}
                    <line x1="10" y1="0" x2="10" y2="100" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="1" />
                    <line x1="35" y1="0" x2="35" y2="100" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="1.5" />
                    <line x1="75" y1="0" x2="75" y2="100" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="1" />
                    <line x1="0" y1="20" x2="100" y2="20" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="1" />
                    <line x1="0" y1="50" x2="100" y2="50" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="2" />
                    <line x1="0" y1="80" x2="100" y2="80" stroke="rgba(6, 182, 212, 0.15)" strokeWidth="1" />
                    
                    {/* Curved road */}
                    <path d="M 0,90 Q 50,50 100,10" fill="none" stroke="rgba(147, 51, 234, 0.3)" strokeWidth="3.5" />

                    {/* Sector regions */}
                    <rect x="15" y="25" width="15" height="20" fill="rgba(6, 182, 212, 0.05)" stroke="rgba(6, 182, 212, 0.1)" strokeWidth="1" />
                    <rect x="40" y="25" width="30" height="20" fill="rgba(147, 51, 234, 0.05)" stroke="rgba(147, 51, 234, 0.1)" strokeWidth="1" />
                    
                    {/* HQ Pointer Node */}
                    <circle cx="35" cy="50" r="10" fill="none" stroke="#06b6d4" strokeWidth="1" className="animate-ping" style={{ transformOrigin: '35px 50px' }} />
                    <circle cx="35" cy="50" r="6" fill="#06b6d4" />
                    <circle cx="35" cy="50" r="2.5" fill="#fff" />
                    {/* New Karur office marker */}
                    <circle cx="70" cy="30" r="5" fill="#ff4d4f" stroke="#fff" strokeWidth="0.5" />
                    <text x="70" y="28" fill="#fff" fontSize="4" textAnchor="middle" fontFamily="sans-serif">Karur</text>
                  </svg>

                  <span className="text-[10px] font-mono text-cyan-400 mt-4">HQ: [LAT 10.9601° N, LON 78.0766° E]</span>
                </div>

              </div>

            </div>

          </div>
        )}

      </main>


      {/* ==================== PAGE 8: SECURE ADMIN CONTROL CENTER ==================== */}
      {isAuthenticated && activeTab === 'dashboard' && (
        <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-12 mb-8">
          <div className="p-8 rounded-3xl border border-cyan-500/40 bg-cyan-950/15 backdrop-blur-xl space-y-6">
            <div className="flex items-center space-x-3.5 pb-4 border-b border-cyan-500/25">
              <Settings className="w-8 h-8 text-cyan-400 animate-spin" style={{ animationDuration: '6s' }} />
              <div>
                <h2 className="text-xl font-bold font-outfit text-white uppercase tracking-wider">Enterprise Security Admin Console</h2>
                <p className="text-xs text-cyan-400">Authoritative telemetry modifications and secure pipeline overrides active.</p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              
              {/* Simulation Speed overrides */}
              <div className="bg-[#030014] p-4 rounded-xl border border-cyan-500/20 space-y-2">
                <span className="text-[10px] text-slate-400 block font-semibold uppercase tracking-wider">Kinematic simulation Speed</span>
                <div className="flex justify-between items-center">
                  <span className="text-lg font-bold text-white font-mono">{adminSimSpeed}x</span>
                  <input 
                    type="range" 
                    min="1" 
                    max="5" 
                    value={adminSimSpeed}
                    onChange={(e) => {
                      setAdminSimSpeed(parseInt(e.target.value));
                      addNotification('info', `Admin Override: Set sim frame offset multiplier to ${e.target.value}x.`);
                    }}
                    className="w-[120px] accent-cyan-400 cursor-pointer" 
                  />
                </div>
              </div>

              {/* Force critical trigger alerts */}
              <div className="bg-[#030014] p-4 rounded-xl border border-cyan-500/20 flex flex-col justify-between">
                <span className="text-[10px] text-slate-400 block font-semibold uppercase tracking-wider">Trigger Broadcast Fall Hazard</span>
                <button 
                  onClick={() => {
                    triggerSimulationPrediction('falling');
                  }}
                  className="w-full py-2.5 rounded bg-red-600 hover:bg-red-700 text-white text-xs font-bold transition-all uppercase tracking-wider cursor-pointer"
                >
                  Force Critical Alert
                </button>
              </div>

              {/* Connected sensors stats */}
              <div className="bg-[#030014] p-4 rounded-xl border border-cyan-500/20 flex items-center justify-between">
                <div className="space-y-1">
                  <span className="text-[10px] text-slate-400 block font-semibold uppercase tracking-wider">Integrated Sensor State</span>
                  <span className="text-lg font-extrabold text-green-400 font-mono">100% ONLINE</span>
                </div>
                <div className="w-9 h-9 rounded-full bg-green-950/20 border border-green-500/30 flex items-center justify-center text-green-400 text-sm font-bold">
                  ✓
                </div>
              </div>

            </div>
          </div>
        </section>
      )}


      {/* ==================== FOOTER ==================== */}
      <footer className="mt-32 border-t border-white/5 bg-[#030014] text-slate-400 py-16 relative z-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 grid grid-cols-1 md:grid-cols-4 gap-8">
          
          <div className="space-y-4">
            <div className="flex items-center space-x-2.5">
              <div className="w-8 h-8 rounded bg-gradient-to-tr from-cyan-500 to-purple-600 flex items-center justify-center">
                <Activity className="w-4 h-4 text-white" />
              </div>
              <span className="text-sm font-bold text-white font-outfit tracking-wide">LIFETRACE METRICS (LI)</span>
            </div>
            <p className="text-xs leading-relaxed max-w-xs text-slate-500">
              Transforming complex human motor activity logs into HIPAA-compliant real-world diagnostics. Driving smart hospitals and computer vision safety.
            </p>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Global Architecture</h4>
            <div className="flex flex-col space-y-2 text-xs">
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('solutions')}>Walking / Running Trackers</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('solutions')}>Fall Dispatches</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('solutions')}>Driver Fatigue Safety</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('solutions')}>Elderly Health telemetries</span>
            </div>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Research Publications</h4>
            <div className="flex flex-col space-y-2 text-xs">
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('research')}>Model performance comparison</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('research')}>CNN Layer Slicers</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('research')}>Time-series LSTM modules</span>
              <span className="hover:text-white cursor-pointer" onClick={() => setActiveTab('research')}>TensorFlow models</span>
            </div>
          </div>

          <div className="space-y-3.5">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Regulatory Standards</h4>
            <div className="grid grid-cols-2 gap-2 text-[9px] font-semibold text-slate-500">
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">FHIR Standard</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">HL7 Compliant</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">HIPAA Certified</span>
              <span className="px-2 py-1.5 rounded bg-white/2 border border-white/5 uppercase">ISO 27001 AI</span>
            </div>
          </div>

        </div>

        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-12 pt-8 border-t border-white/5 flex flex-col sm:flex-row justify-between items-center text-xs">
          <span>© 2026 Lifetrace Metrics (LI) Pvt. Limited. All Rights Reserved.</span>
          <div className="flex space-x-6 mt-4 sm:mt-0">
            <span className="hover:underline cursor-pointer">Privacy Policy</span>
            <span className="hover:underline cursor-pointer">Terms & Conditions</span>
            <span className="hover:underline cursor-pointer">Security Certifications</span>
          </div>
        </div>
      </footer>


      {/* ==================== INTERACTIVE AI FLOATING CHATBOT ==================== */}
      <div className="fixed bottom-6 right-6 z-40">
        {!chatbotOpen ? (
          <button 
            onClick={() => setChatbotOpen(true)}
            className="w-14 h-14 rounded-full bg-gradient-to-tr from-cyan-500 to-purple-600 text-white flex items-center justify-center shadow-2xl shadow-cyan-500/20 hover:scale-105 active:scale-95 transition-all cursor-pointer relative group"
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
            
            {/* Chatbot Header */}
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

            {/* Chatbot Message Box */}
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

            {/* Chatbot Input form */}
            <form onSubmit={handleChatSubmit} className="p-3 border-t border-white/10 bg-[#030014]/60 flex items-center space-x-2">
              <input 
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask about fall detection, models, or APIs..."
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


      {/* ==================== SECURE LOGIN MODAL ==================== */}
      {showLoginModal && (
        <div className="fixed inset-0 z-50 bg-[#030014]/90 backdrop-blur-md flex items-center justify-center px-4">
          <div className="w-full max-w-md p-8 rounded-3xl border border-white/10 bg-[#0d0929]/95 backdrop-blur-2xl shadow-2xl relative space-y-6 animate-float">
            
            <div className="text-center space-y-2">
              <div className="w-12 h-12 rounded-xl bg-purple-500/15 border border-purple-500/35 flex items-center justify-center mx-auto">
                <Lock className="w-6 h-6 text-purple-400" />
              </div>
              <h3 className="text-2xl font-bold font-outfit text-white">Security Portal</h3>
              <p className="text-xs text-slate-400">Enter enterprise credentials to access admin controls.</p>
            </div>

            <form onSubmit={handleAdminLogin} className="space-y-4">
              {loginError && (
                <div className="p-3 rounded bg-red-950/20 border border-red-500/30 text-red-400 text-xs font-semibold text-center">
                  {loginError}
                </div>
              )}
              
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-400">Username</label>
                <input 
                  type="text" 
                  value={loginUsername}
                  onChange={(e) => setLoginUsername(e.target.value)}
                  className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                  placeholder="admin"
                  required
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-slate-400">Password</label>
                <input 
                  type="password" 
                  value={loginPassword}
                  onChange={(e) => setLoginPassword(e.target.value)}
                  className="w-full px-4 py-3 rounded-lg bg-white/5 border border-white/10 focus:border-cyan-500 focus:outline-none text-white text-sm"
                  placeholder="••••••••"
                  required
                />
              </div>

              <button 
                type="submit"
                className="w-full py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-600 text-white font-bold text-sm shadow-lg shadow-cyan-500/10 cursor-pointer"
              >
                Authenticate Secure Session
              </button>
            </form>

            <button 
              onClick={() => {
                setShowLoginModal(false);
                setLoginError('');
              }}
              className="w-full text-center text-xs text-slate-500 hover:text-slate-300 font-semibold cursor-pointer"
            >
              Cancel Access
            </button>

          </div>
        </div>
      )}

    </div>
  );
}
