// Global variables
let videoElement = document.getElementById('videoElement');
let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
let isDetecting = false;
let stream = null;
let modelsLoaded = false;
let attentionFrames = [];
const maxFrames = 30; // Track last 30 frames for attention score

// UI Elements
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const cameraStatus = document.getElementById('cameraStatus');
const detectionStatus = document.getElementById('detectionStatus');
const currentState = document.getElementById('currentState');
const facesCount = document.getElementById('facesCount');
const attentionScore = document.getElementById('attentionScore');
const attentionBar = document.getElementById('attentionBar');

// Load face-api models
async function loadModels() {
    const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
    
    try {
        updateDetectionStatus('Loading models...');
        
        await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
        await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
        
        modelsLoaded = true;
        updateDetectionStatus('Models loaded');
        console.log('Face detection models loaded successfully');
    } catch (error) {
        console.error('Error loading models:', error);
        updateDetectionStatus('Error loading models');
        alert('Failed to load face detection models. Please refresh the page.');
    }
}

// Start webcam
async function startWebcam() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 1280 },
                height: { ideal: 720 }
            } 
        });
        
        videoElement.srcObject = stream;
        updateCameraStatus('Active');
        
        videoElement.addEventListener('loadeddata', () => {
            canvas.width = videoElement.videoWidth;
            canvas.height = videoElement.videoHeight;
        });
        
        return true;
    } catch (error) {
        console.error('Error accessing webcam:', error);
        updateCameraStatus('Error');
        alert('Cannot access webcam. Please check permissions.');
        return false;
    }
}

// Stop webcam
function stopWebcam() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        videoElement.srcObject = null;
        stream = null;
        updateCameraStatus('Stopped');
    }
}

// Analyze head pose for attention detection
function isPersonAttentive(landmarks) {
    // Get key facial landmarks
    const nose = landmarks.getNose();
    const leftEye = landmarks.getLeftEye();
    const rightEye = landmarks.getRightEye();
    const jawline = landmarks.getJawOutline();
    
    // Calculate center points
    const leftEyeCenter = getCenter(leftEye);
    const rightEyeCenter = getCenter(rightEye);
    const noseCenter = getCenter(nose);
    
    // Calculate eye distance and nose position relative to eyes
    const eyeDistance = Math.abs(rightEyeCenter.x - leftEyeCenter.x);
    const noseToLeftEye = Math.abs(noseCenter.x - leftEyeCenter.x);
    const noseToRightEye = Math.abs(noseCenter.x - rightEyeCenter.x);
    
    // Check horizontal alignment (head rotation)
    const horizontalRatio = noseToLeftEye / noseToRightEye;
    const isHorizontallyAligned = horizontalRatio > 0.7 && horizontalRatio < 1.3;
    
    // Check vertical alignment (head tilt up/down)
    const eyeY = (leftEyeCenter.y + rightEyeCenter.y) / 2;
    const noseY = noseCenter.y;
    const verticalDistance = noseY - eyeY;
    const isVerticallyAligned = verticalDistance > eyeDistance * 0.3 && verticalDistance < eyeDistance * 1.2;
    
    // Calculate jawline width to detect if face is turned away
    const jawWidth = Math.abs(jawline[0].x - jawline[16].x);
    const isJawAligned = jawWidth > eyeDistance * 1.8;
    
    // Person is attentive if face is properly aligned
    return isHorizontallyAligned && isVerticallyAligned && isJawAligned;
}

// Get center point of landmarks
function getCenter(points) {
    let x = 0, y = 0;
    points.forEach(point => {
        x += point.x;
        y += point.y;
    });
    return { x: x / points.length, y: y / points.length };
}

// Update attention statistics
function updateAttentionStats(isAttentive) {
    attentionFrames.push(isAttentive ? 1 : 0);
    
    if (attentionFrames.length > maxFrames) {
        attentionFrames.shift();
    }
    
    const attentiveFrames = attentionFrames.reduce((a, b) => a + b, 0);
    const percentage = Math.round((attentiveFrames / attentionFrames.length) * 100);
    
    attentionScore.textContent = percentage + '%';
    attentionBar.style.width = percentage + '%';
    
    // Update current state badge
    if (isAttentive) {
        currentState.textContent = 'Listening';
        currentState.className = 'state-badge listening';
    } else {
        currentState.textContent = 'Not Listening';
        currentState.className = 'state-badge not-listening';
    }
}

// Main detection loop
async function detectFaces() {
    if (!isDetecting) return;
    
    const detections = await faceapi
        .detectAllFaces(videoElement, new faceapi.TinyFaceDetectorOptions())
        .withFaceLandmarks();
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Update face count
    facesCount.textContent = detections.length;
    
    if (detections.length > 0) {
        detections.forEach(detection => {
            const { box } = detection.detection;
            const landmarks = detection.landmarks;
            
            // Check if person is attentive
            const isAttentive = isPersonAttentive(landmarks);
            
            // Update stats for first face only
            if (detection === detections[0]) {
                updateAttentionStats(isAttentive);
            }
            
            // Draw bounding box
            ctx.strokeStyle = isAttentive ? '#48bb78' : '#f56565';
            ctx.lineWidth = 3;
            ctx.strokeRect(box.x, box.y, box.width, box.height);
            
            // Draw label
            if (!isAttentive) {
                ctx.fillStyle = '#f56565';
                ctx.fillRect(box.x, box.y - 30, box.width, 30);
                ctx.fillStyle = 'white';
                ctx.font = 'bold 20px Arial';
                ctx.fillText('Not Listening', box.x + 10, box.y - 8);
            } else {
                ctx.fillStyle = '#48bb78';
                ctx.fillRect(box.x, box.y - 30, box.width, 30);
                ctx.fillStyle = 'white';
                ctx.font = 'bold 20px Arial';
                ctx.fillText('Listening', box.x + 10, box.y - 8);
            }
            
            // Draw facial landmarks (optional - for debugging)
            // drawLandmarks(landmarks);
        });
    } else {
        currentState.textContent = 'No Face Detected';
        currentState.className = 'state-badge neutral';
    }
    
    requestAnimationFrame(detectFaces);
}

// Optional: Draw facial landmarks
function drawLandmarks(landmarks) {
    const drawOptions = {
        lineWidth: 1,
        color: 'yellow'
    };
    faceapi.draw.drawFaceLandmarks(canvas, landmarks, drawOptions);
}

// Update UI status
function updateCameraStatus(status) {
    cameraStatus.textContent = status;
    cameraStatus.style.background = status === 'Active' ? '#48bb78' : '#edf2f7';
    cameraStatus.style.color = status === 'Active' ? 'white' : '#4a5568';
}

function updateDetectionStatus(status) {
    detectionStatus.textContent = status;
    if (status === 'Active') {
        detectionStatus.style.background = '#48bb78';
        detectionStatus.style.color = 'white';
    } else if (status.includes('Error')) {
        detectionStatus.style.background = '#f56565';
        detectionStatus.style.color = 'white';
    } else {
        detectionStatus.style.background = '#edf2f7';
        detectionStatus.style.color = '#4a5568';
    }
}

// Event Listeners
startBtn.addEventListener('click', async () => {
    if (!modelsLoaded) {
        await loadModels();
    }
    
    const webcamStarted = await startWebcam();
    if (!webcamStarted) return;
    
    isDetecting = true;
    updateDetectionStatus('Active');
    
    startBtn.disabled = true;
    stopBtn.disabled = false;
    
    // Wait for video to be ready
    videoElement.addEventListener('playing', () => {
        detectFaces();
    }, { once: true });
});

stopBtn.addEventListener('click', () => {
    isDetecting = false;
    stopWebcam();
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    updateDetectionStatus('Stopped');
    
    startBtn.disabled = false;
    stopBtn.disabled = true;
    
    // Reset stats
    attentionFrames = [];
    currentState.textContent = 'N/A';
    currentState.className = 'state-badge neutral';
    facesCount.textContent = '0';
    attentionScore.textContent = '0%';
    attentionBar.style.width = '0%';
});

// Load models on page load
window.addEventListener('load', () => {
    loadModels();
});