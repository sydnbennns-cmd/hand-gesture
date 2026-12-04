import * as THREE from 'three';
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import './style.css';

const MODEL_VERSION = '1.2.3';
const HAND_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MODEL_VERSION}/wasm`;

const el = {
  stage: document.querySelector('#stage'),
  video: document.querySelector('#cameraVideo'),
  threeCanvas: document.querySelector('#threeLayer'),
  personCanvas: document.querySelector('#personLayer'),
  stageMessage: document.querySelector('#stageMessage'),
  cameraStatus: document.querySelector('#cameraStatus'),
  gestureName: document.querySelector('#gestureName'),
  gestureSymbol: document.querySelector('#gestureSymbol'),
  fpsValue: document.querySelector('#fpsValue'),
  modelStatus: document.querySelector('#modelStatus'),
  startButton: document.querySelector('#startButton'),
  switchButton: document.querySelector('#switchButton'),
  mirrorButton: document.querySelector('#mirrorButton'),
  fullscreenButton: document.querySelector('#fullscreenButton'),
  intensityRange: document.querySelector('#intensityRange'),
  intensityValue: document.querySelector('#intensityValue'),
  qualitySelect: document.querySelector('#qualitySelect'),
  occlusionToggle: document.querySelector('#occlusionToggle'),
  ambientToggle: document.querySelector('#ambientToggle'),
  overlayVideo: document.querySelector('#gestureOverlayVideo'),
  installButton: document.querySelector('#installButton'),
  controlPanel: document.querySelector('#controlPanel'),
  sheetBackdrop: document.querySelector('#sheetBackdrop'),
  sheetClose: document.querySelector('#sheetClose'),
  mobileStart: document.querySelector('#mobileStart'),
  mobileSwitch: document.querySelector('#mobileSwitch'),
  mobileMirror: document.querySelector('#mobileMirror'),
  mobileSettings: document.querySelector('#mobileSettings'),
};

let handLandmarker = null;
let poseLandmarker = null;
let cameraStream = null;
let cameraFacing = 'user';
let cameraRunning = false;
let modelsReady = false;
let modelLoadPromise = null;
let lastInferenceAt = 0;
const isMobileDevice = window.matchMedia('(pointer: coarse)').matches
  || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
let inferenceInterval = isMobileDevice ? 150 : 90;
const POSE_INTERVAL = isMobileDevice ? 320 : 200;
const MAX_PARTICLES = isMobileDevice ? 240 : 520;
let particleLimit = MAX_PARTICLES;
let lastPoseAt = 0;
let lastCompositeAt = 0;
let pageVisible = !document.hidden;
let lastVideoTime = -1;
let lastMask = null;
let maskAvailable = false;
let stageWidth = 0;
let stageHeight = 0;
let pixelRatio = 1;
let fpsFrames = 0;
let fpsStartedAt = performance.now();
let activeGesture = 'none';
let candidateGesture = 'none';
let candidateFrames = 0;
let lastHands = [];
let intensity = Number(el.intensityRange.value) / 75;
let lastInferenceErrorAt = 0;

const personCanvasContext = el.personCanvas.getContext('2d', { alpha: true, desynchronized: true });
const maskCanvas = document.createElement('canvas');
const maskContext = maskCanvas.getContext('2d', { willReadFrequently: true });

// ---------------------------------
// Small math helpers
// ---------------------------------
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, value) => {
  const t = clamp((value - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const distance2D = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function setModelStatus(message, state = '') {
  el.modelStatus.className = `model-status ${state}`.trim();
  el.modelStatus.querySelector('span:last-child').textContent = message;
}

const gestureVideos = {
  heart: './assets/for 🫶.mp4',
  rock: './assets/for 🤘.mp4',
  thumbsDown: './assets/for 👎.mp4',
};

function updateGestureVideo(gesture) {
  const src = gestureVideos[gesture];
  if (src) {
    el.overlayVideo.src = src;
    el.overlayVideo.style.display = 'block';
    el.overlayVideo.play().catch(() => {});
  } else {
    el.overlayVideo.pause();
    el.overlayVideo.currentTime = 0;
    el.overlayVideo.style.display = 'none';
  }
}

function setGestureUI(gesture) {
  const labels = {
    none: ['✧', cameraRunning ? 'Show a hand gesture' : 'Waiting for camera'],
    heart: ['♡', 'Heart bloom'],
    fingerHeart: ['🫰', 'Finger-heart sparks'],
    openPalm: ['✋', 'Energy pulse'],
    fist: ['✊', 'Shockwave'],
    peace: ['✌', 'Star butterflies'],
    rock: ['🤘', 'Arcane lightning'],
    thumbsUp: ['👍', 'Golden blessing'],
    thumbsDown: ['👎', 'Shadow curse'],
  };
  const [symbol, label] = labels[gesture] || labels.none;
  el.gestureSymbol.textContent = symbol;
  el.gestureName.textContent = label;
  updateGestureVideo(gesture);
}

// ---------------------------------
// Gesture recognition from 21 hand landmarks
// ---------------------------------
function isFingerExtended(hand, tipIndex, pipIndex) {
  const wrist = hand[0];
  return distance2D(hand[tipIndex], wrist) > distance2D(hand[pipIndex], wrist) * 1.12;
}

function isThumbExtended(hand) {
  const palm = hand[9];
  return distance2D(hand[4], palm) > distance2D(hand[3], palm) * 1.18;
}

function classifyGesture(hands) {
  if (!hands || hands.length === 0) return 'none';

  if (hands.length >= 2) {
    const a = hands[0];
    const b = hands[1];
    const indexTipsTouch = distance2D(a[8], b[8]) < 0.25;
    const thumbTipsTouch = distance2D(a[4], b[4]) < 0.28;
    const wristsApart = distance2D(a[0], b[0]) > 0.12;
    if (indexTipsTouch && thumbTipsTouch && wristsApart) return 'heart';
  }

  for (const hand of hands) {
    const index = isFingerExtended(hand, 8, 6);
    const middle = isFingerExtended(hand, 12, 10);
    const ring = isFingerExtended(hand, 16, 14);
    const pinky = isFingerExtended(hand, 20, 18);
    const thumb = isThumbExtended(hand);
    const thumbIndexPinch = distance2D(hand[4], hand[8]) < 0.075;

    if (thumbIndexPinch && !middle && !ring && !pinky) return 'fingerHeart';
    if (index && middle && ring && pinky && thumb) return 'openPalm';
    if (index && pinky && !middle && !ring) return 'rock';
    if (index && middle && !ring && !pinky) return 'peace';
    if (thumb && !index && !middle && !ring && !pinky && hand[4].y < hand[3].y) return 'thumbsUp';
    if (!index && !middle && !ring && !pinky && thumb && hand[4].y > hand[3].y + 0.04) return 'thumbsDown';
    if (!index && !middle && !ring && !pinky && !thumb) return 'fist';
  }

  return 'none';
}

function updateGestureStability(rawGesture) {
  if (rawGesture === candidateGesture) candidateFrames += 1;
  else {
    candidateGesture = rawGesture;
    candidateFrames = 1;
  }

  const neededFrames = rawGesture === 'none' ? 2 : 1;
  if (candidateFrames >= neededFrames && activeGesture !== candidateGesture) {
    activeGesture = candidateGesture;
    setGestureUI(activeGesture);
    const anchor = getGestureAnchor(lastHands, activeGesture);
    effectWorld.onGestureChanged(activeGesture, anchor);
  }
}

function getGestureAnchor(hands, gesture = activeGesture) {
  if (!hands || hands.length === 0) return { x: 0.5, y: 0.5 };
  if (gesture === 'heart' && hands.length >= 2) {
    return {
      x: (hands[0][8].x + hands[1][8].x + hands[0][4].x + hands[1][4].x) / 4,
      y: (hands[0][8].y + hands[1][8].y + hands[0][4].y + hands[1][4].y) / 4,
    };
  }
  const points = hands.map((hand) => hand[9]);
  return {
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
  };
}

// ---------------------------------
// Three.js scene and fantasy particles
// ---------------------------------
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 80);
camera.position.set(0, 0, 9);

const renderer = new THREE.WebGLRenderer({
  canvas: el.threeCanvas,
  alpha: true,
  antialias: !isMobileDevice,
  powerPreference: 'high-performance',
  premultipliedAlpha: false,
});
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 2.2;

scene.add(new THREE.AmbientLight(0xffd7f9, 2.5));
const keyLight = new THREE.PointLight(0xff22b0, 60, 35);
keyLight.position.set(-4, 4, 6);
scene.add(keyLight);
const fillLight = new THREE.PointLight(0x00f0ff, 50, 35);
fillLight.position.set(4, -3, 5);
scene.add(fillLight);
const rimLight = new THREE.PointLight(0x9922ff, 45, 30);
rimLight.position.set(0, 5, -2);
scene.add(rimLight);

const particleGroup = new THREE.Group();
const ringGroup = new THREE.Group();
const ambientGroup = new THREE.Group();
scene.add(particleGroup, ringGroup, ambientGroup);

function createHeartGeometry() {
  const shape = new THREE.Shape();
  shape.moveTo(0, -0.52);
  shape.bezierCurveTo(-0.12, -0.35, -0.62, -0.06, -0.62, 0.28);
  shape.bezierCurveTo(-0.62, 0.67, -0.13, 0.78, 0, 0.43);
  shape.bezierCurveTo(0.13, 0.78, 0.62, 0.67, 0.62, 0.28);
  shape.bezierCurveTo(0.62, -0.06, 0.12, -0.35, 0, -0.52);
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: 0.2,
    bevelEnabled: true,
    bevelSegments: 3,
    steps: 1,
    bevelSize: 0.055,
    bevelThickness: 0.055,
    curveSegments: 12,
  });
  geometry.center();
  return geometry;
}

const sharedGeometry = {
  heart: createHeartGeometry(),
  orb: new THREE.IcosahedronGeometry(0.12, 1),
  star: new THREE.OctahedronGeometry(0.15, 0),
  diamond: new THREE.DodecahedronGeometry(0.13, 0),
  ring: new THREE.TorusGeometry(0.5, 0.018, 8, 56),
  smallRing: new THREE.TorusGeometry(0.34, 0.012, 7, 42),
};

const palette = {
  heart: 0xff0088,
  fingerHeart: 0xff33cc,
  openPalm: 0x00ffff,
  fist: 0xff6600,
  peace: 0x00aaff,
  rock: 0xaa00ff,
  thumbsUp: 0xffcc00,
  thumbsDown: 0xff3300,
  ambient: 0x8844ff,
};

const rings = [];
const bolts = [];
let lastEmissionAt = 0;
let lastAmbientAt = 0;
let lastWorldGesture = 'none';
let ambientEnabled = true;

// ---------------------------------
// Instanced particles: one draw call per shape instead of one per particle.
// ---------------------------------
const PARTICLE_KINDS = ['heart', 'orb', 'star', 'diamond'];
const particleMaterial = new THREE.MeshBasicMaterial({
  color: 0xffffff,
  transparent: true,
  opacity: 1,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
  toneMapped: false,
});
const particlePools = {};
const particleDummy = new THREE.Object3D();
let particleCount = 0;
for (const kind of PARTICLE_KINDS) {
  const mesh = new THREE.InstancedMesh(sharedGeometry[kind], particleMaterial, MAX_PARTICLES);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_PARTICLES * 3), 3);
  mesh.count = 0;
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;
  particleGroup.add(mesh);
  particlePools[kind] = { mesh, items: [] };
}

function writeParticleMatrix(mesh, index, particle) {
  const progress = 1 - particle.life / particle.maxLife;
  const fade = Math.min(1, particle.life / (particle.maxLife * 0.25));
  const pulse = 1 + Math.sin(particle.wobble) * 0.08;
  const scale = particle.baseScale * pulse * (0.82 + progress * 0.18) * fade;
  particleDummy.position.set(particle.x, particle.y, particle.z);
  particleDummy.rotation.set(particle.rx, particle.ry, particle.rz);
  particleDummy.scale.setScalar(scale);
  particleDummy.updateMatrix();
  mesh.setMatrixAt(index, particleDummy.matrix);
}

function addParticle(kind, position, velocity, size = 0.2, color = 0xff8fd9, life = 2.3) {
  if (particleCount >= particleLimit) return;
  const pool = particlePools[kind] || particlePools.star;
  const items = pool.items;
  const item = {
    x: position.x,
    y: position.y,
    z: position.z,
    vx: velocity.x,
    vy: velocity.y,
    vz: velocity.z,
    rx: Math.random() * 0.5,
    ry: Math.random() * 0.5,
    rz: Math.random() * Math.PI,
    spinX: (Math.random() - 0.5) * 2.4,
    spinY: (Math.random() - 0.5) * 2.4,
    spinZ: (Math.random() - 0.5) * 2.4,
    wobble: Math.random() * Math.PI * 2,
    baseScale: size,
    life,
    maxLife: life,
    color: new THREE.Color(color),
  };
  items.push(item);
  const index = items.length - 1;
  pool.mesh.setColorAt(index, item.color);
  pool.mesh.count = items.length;
  if (pool.mesh.instanceColor) pool.mesh.instanceColor.needsUpdate = true;
  particleCount += 1;
}

function normToStage(point) {
  const videoWidth = el.video.videoWidth || 640;
  const videoHeight = el.video.videoHeight || 480;
  const sourceAspect = videoWidth / videoHeight;
  const destinationAspect = stageWidth / Math.max(1, stageHeight);
  let x = point.x;
  let y = point.y;
  if (sourceAspect > destinationAspect) {
    const visibleWidth = videoHeight * destinationAspect;
    const cropX = (videoWidth - visibleWidth) / 2;
    x = (point.x * videoWidth - cropX) / visibleWidth;
  } else {
    const visibleHeight = videoWidth / destinationAspect;
    const cropY = (videoHeight - visibleHeight) / 2;
    y = (point.y * videoHeight - cropY) / visibleHeight;
  }
  return { x: clamp(x, -0.15, 1.15), y: clamp(y, -0.15, 1.15) };
}

function screenToWorld(point, z = 0) {
  const mapped = normToStage(point);
  const distance = camera.position.z - z;
  const visibleHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * distance;
  const visibleWidth = visibleHeight * camera.aspect;
  return new THREE.Vector3((mapped.x - 0.5) * visibleWidth, (0.5 - mapped.y) * visibleHeight, z);
}

function addRing(position, color = 0xc19aff, size = 1, life = 1.1) {
  const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(sharedGeometry.ring, material);
  mesh.position.copy(position);
  mesh.scale.setScalar(size);
  mesh.rotation.set(Math.random() * 0.3, Math.random() * 0.3, Math.random() * Math.PI);
  ringGroup.add(mesh);
  rings.push({ mesh, life, maxLife: life, growth: 1.8 + Math.random() * 0.8 });
}

function addBolt(start, end, color = 0xc69aff) {
  const points = [start.clone()];
  const segments = 8;
  for (let i = 1; i < segments; i += 1) {
    const t = i / segments;
    const base = start.clone().lerp(end, t);
    base.x += (Math.random() - 0.5) * 0.48;
    base.y += (Math.random() - 0.5) * 0.48;
    base.z += (Math.random() - 0.5) * 0.28;
    points.push(base);
  }
  points.push(end.clone());
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
  const line = new THREE.Line(geometry, material);
  line.renderOrder = 2;
  scene.add(line);
  bolts.push({ line, life: 0.22, maxLife: 0.22 });
}

function getAnchorWorld(gesture = activeGesture) {
  const raw = getGestureAnchor(lastHands, gesture);
  return screenToWorld(raw, -0.18);
}

const effectWorld = {
  onGestureChanged(gesture, anchor) {
    if (gesture === 'none') return;
    const point = screenToWorld(anchor, -0.18);
    const color = palette[gesture] || palette.ambient;
    addRing(point, color, gesture === 'heart' ? 0.5 : 0.34, 0.9);

    if (gesture === 'fist') {
      addRing(point, 0xffbd78, 0.25, 0.8);
      for (let i = 0; i < 24; i += 1) {
        const angle = Math.random() * Math.PI * 2;
        const velocity = new THREE.Vector3(Math.cos(angle), Math.sin(angle), (Math.random() - 0.5) * 0.5).multiplyScalar(1.6 + Math.random() * 1.7);
        addParticle('diamond', point.clone(), velocity, 0.08 + Math.random() * 0.07, color, 0.75 + Math.random() * 0.6);
      }
    }

    if (gesture === 'rock' && lastHands[0]) {
      const hand = lastHands[0];
      addBolt(screenToWorld(hand[8], -0.1), screenToWorld(hand[20], -0.12), color);
      addBolt(screenToWorld(hand[20], -0.12), point, 0x8deaff);
    }

    if (gesture === 'thumbsUp') {
      addRing(point, color, 0.42, 1.5);
      for (let i = 0; i < 15; i += 1) {
        const angle = (i / 15) * Math.PI * 2;
        const velocity = new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0.1).multiplyScalar(0.7);
        addParticle('star', point.clone(), velocity, 0.09, color, 1.3);
      }
    }
  },

  update(time, delta) {
    const point = getAnchorWorld(activeGesture);
    const amount = intensity;
    if (activeGesture !== 'none' && time - lastEmissionAt > emissionInterval(activeGesture) / amount) {
      lastEmissionAt = time;
      const color = palette[activeGesture] || palette.ambient;
      const spread = activeGesture === 'heart' ? 0.7 : 0.36;
      const origin = point.clone();
      origin.x += (Math.random() - 0.5) * spread;
      origin.y += (Math.random() - 0.5) * spread;
      origin.z += (Math.random() - 0.5) * 0.65;

      switch (activeGesture) {
        case 'heart': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.9, 0.55 + Math.random() * 0.8, (Math.random() - 0.5) * 0.6);
          addParticle('heart', origin, velocity, 0.14 + Math.random() * 0.18, color, 2.4 + Math.random() * 1.2);
          if (Math.random() > 0.45) addParticle('star', origin.clone(), velocity.clone().multiplyScalar(0.8), 0.07, 0x9aeaff, 1.7);
          break;
        }
        case 'fingerHeart': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.9, 0.35 + Math.random() * 0.7, (Math.random() - 0.5) * 0.3);
          addParticle('heart', origin, velocity, 0.08 + Math.random() * 0.07, color, 1.35);
          break;
        }
        case 'openPalm': {
          const angle = Math.random() * Math.PI * 2;
          const velocity = new THREE.Vector3(Math.cos(angle), Math.sin(angle), (Math.random() - 0.5) * 0.6).multiplyScalar(0.9 + Math.random() * 1.3);
          addParticle(Math.random() > 0.5 ? 'orb' : 'star', origin, velocity, 0.07 + Math.random() * 0.07, color, 1.1);
          if (Math.random() > 0.84) addRing(point, color, 0.22, 0.72);
          break;
        }
        case 'fist': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 2.2, (Math.random() - 0.5) * 2.2, (Math.random() - 0.5) * 1.5);
          addParticle('diamond', origin, velocity, 0.055 + Math.random() * 0.05, color, 0.65);
          break;
        }
        case 'peace': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.65, 0.5 + Math.random() * 0.85, (Math.random() - 0.5) * 0.5);
          addParticle('star', origin, velocity, 0.09 + Math.random() * 0.06, color, 1.7);
          break;
        }
        case 'rock': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 1.6, (Math.random() - 0.5) * 1.1);
          addParticle('diamond', origin, velocity, 0.06 + Math.random() * 0.05, color, 0.65);
          if (Math.random() > 0.72 && lastHands[0]) {
            addBolt(screenToWorld(lastHands[0][8]), screenToWorld(lastHands[0][20]), color);
          }
          break;
        }
        case 'thumbsUp': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.55, 0.55 + Math.random() * 0.65, (Math.random() - 0.5) * 0.45);
          addParticle('star', origin, velocity, 0.09 + Math.random() * 0.07, color, 1.6);
          break;
        }
        case 'thumbsDown': {
          const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.8, -0.5 - Math.random() * 0.6, (Math.random() - 0.5) * 0.4);
          addParticle('orb', origin, velocity, 0.08 + Math.random() * 0.06, color, 1.4);
          break;
        }
        default:
          break;
      }
    }

    if (ambientEnabled && time - lastAmbientAt > 0.22 / amount) {
      lastAmbientAt = time;
      const worldWidth = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)) * camera.position.z * camera.aspect;
      const worldHeight = worldWidth / camera.aspect;
      const edge = Math.floor(Math.random() * 4);
      let x = (Math.random() - 0.5) * worldWidth;
      let y = (Math.random() - 0.5) * worldHeight;
      if (edge === 0) x = -worldWidth * 0.52;
      if (edge === 1) x = worldWidth * 0.52;
      if (edge === 2) y = worldHeight * 0.52;
      if (edge === 3) y = -worldHeight * 0.52;
      const start = new THREE.Vector3(x, y, -0.7 - Math.random() * 1.8);
      const velocity = new THREE.Vector3((Math.random() - 0.5) * 0.12, 0.08 + Math.random() * 0.2, 0);
      addParticle('star', start, velocity, 0.025 + Math.random() * 0.035, palette.ambient, 2.2 + Math.random() * 2);
    }

    for (const kind of PARTICLE_KINDS) {
      const pool = particlePools[kind];
      const items = pool.items;
      const mesh = pool.mesh;
      for (let i = items.length - 1; i >= 0; i -= 1) {
        const particle = items[i];
        particle.life -= delta;
        particle.x += particle.vx * delta;
        particle.y += particle.vy * delta;
        particle.z += particle.vz * delta;
        particle.vy -= delta * 0.12;
        particle.rx += particle.spinX * delta;
        particle.ry += particle.spinY * delta;
        particle.rz += particle.spinZ * delta;
        particle.wobble += delta * 2.4;
        if (particle.life <= 0) {
          const last = items.pop();
          particleCount -= 1;
          if (i < items.length) {
            items[i] = last;
            mesh.setColorAt(i, last.color);
            writeParticleMatrix(mesh, i, last);
            if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
          }
          continue;
        }
        writeParticleMatrix(mesh, i, particle);
      }
      mesh.count = items.length;
      mesh.instanceMatrix.needsUpdate = true;
    }

    for (let i = rings.length - 1; i >= 0; i -= 1) {
      const ring = rings[i];
      ring.life -= delta;
      const progress = 1 - ring.life / ring.maxLife;
      const scale = 1 + progress * ring.growth;
      ring.mesh.scale.setScalar(scale);
      ring.mesh.material.opacity = Math.max(0, 0.82 * (1 - progress));
      ring.mesh.rotation.z += delta * 0.45;
      if (ring.life <= 0) {
        ringGroup.remove(ring.mesh);
        ring.mesh.material.dispose();
        rings.splice(i, 1);
      }
    }

    for (let i = bolts.length - 1; i >= 0; i -= 1) {
      const bolt = bolts[i];
      bolt.life -= delta;
      bolt.line.material.opacity = clamp(bolt.life / bolt.maxLife, 0, 1);
      if (bolt.life <= 0) {
        scene.remove(bolt.line);
        bolt.line.geometry.dispose();
        bolt.line.material.dispose();
        bolts.splice(i, 1);
      }
    }
  },
};

function emissionInterval(gesture) {
  const intervals = { heart: 35, fingerHeart: 30, openPalm: 35, fist: 25, peace: 40, rock: 30, thumbsUp: 40, thumbsDown: 35 };
  return intervals[gesture] || 50;
}

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const delta = Math.min(0.04, Math.max(0.001, (now - animate.lastTime) / 1000 || 0.016));
  animate.lastTime = now;

  if (!pageVisible) {
    fpsFrames = 0;
    fpsStartedAt = now;
    return;
  }

  if (cameraRunning && el.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    if (now - lastInferenceAt >= inferenceInterval && el.video.currentTime !== lastVideoTime) {
      lastInferenceAt = now;
      lastVideoTime = el.video.currentTime;
      runInference(now);
    }
    // Full-frame foreground compositing is expensive; 30fps is visually enough
    // because the segmentation mask itself only refreshes a few times a second.
    if (now - lastCompositeAt >= 33) {
      lastCompositeAt = now;
      drawForegroundPerson();
    }
  }

  effectWorld.update(now, delta);
  renderer.render(scene, camera);

  fpsFrames += 1;
  if (now - fpsStartedAt >= 700) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsStartedAt));
    el.fpsValue.textContent = String(fps);
    fpsFrames = 0;
    fpsStartedAt = now;
    if (isMobileDevice) {
      if (fps < 35) {
        particleLimit = 120;
        inferenceInterval = Math.max(inferenceInterval, 190);
      } else if (fps > 52) {
        particleLimit = MAX_PARTICLES;
        inferenceInterval = 150;
      }
    }
  }
}
animate.lastTime = performance.now();
requestAnimationFrame(animate);

function runInference(timestamp) {
  // The 3D canvas must remain visible even if body segmentation is unavailable.
  // Occlusion is an enhancement, not a prerequisite for rendering effects.
  el.threeCanvas.style.opacity = '1';

  if (handLandmarker) {
    try {
      const handResult = handLandmarker.detectForVideo(el.video, timestamp);
      lastHands = handResult.landmarks || [];
      const rawGesture = classifyGesture(lastHands);
      updateGestureStability(rawGesture);
    } catch (error) {
      if (timestamp - lastInferenceErrorAt > 3000) {
        console.warn('MediaPipe hand inference warning:', error);
        lastInferenceErrorAt = timestamp;
      }
    }
  }

  if (poseLandmarker && timestamp - lastPoseAt >= POSE_INTERVAL) {
    lastPoseAt = timestamp;
    try {
      const poseResult = poseLandmarker.detectForVideo(el.video, timestamp);
      const mask = poseResult.segmentationMasks?.[0] || null;
      if (mask) {
        const values = mask.getAsFloat32Array();
        lastMask = { width: mask.width, height: mask.height, values };
        updateMaskCanvas(lastMask);
        maskAvailable = true;
        el.personCanvas.style.opacity = el.occlusionToggle.checked ? '1' : '0';
      } else {
        lastMask = null;
        maskAvailable = false;
        el.personCanvas.style.opacity = '0';
      }
    } catch (error) {
      // If the pose model or its segmentation output fails, keep effects visible
      // over the camera instead of hiding the entire Three.js layer.
      lastMask = null;
      maskAvailable = false;
      el.personCanvas.style.opacity = '0';
      if (timestamp - lastInferenceErrorAt > 3000) {
        console.warn('MediaPipe pose inference warning:', error);
        lastInferenceErrorAt = timestamp;
      }
    }
  } else {
    lastMask = null;
    maskAvailable = false;
    el.personCanvas.style.opacity = '0';
  }
}

// ---------------------------------
// Person foreground compositing
// ---------------------------------
function drawCover(context, source, sourceWidth, sourceHeight, width, height) {
  const sourceAspect = sourceWidth / sourceHeight;
  const targetAspect = width / height;
  let sx = 0;
  let sy = 0;
  let sw = sourceWidth;
  let sh = sourceHeight;
  if (sourceAspect > targetAspect) {
    sw = sourceHeight * targetAspect;
    sx = (sourceWidth - sw) / 2;
  } else {
    sh = sourceWidth / targetAspect;
    sy = (sourceHeight - sh) / 2;
  }
  context.drawImage(source, sx, sy, sw, sh, 0, 0, width, height);
}

let maskImageData = null;
function updateMaskCanvas(maskData) {
  const { width, height, values } = maskData;
  if (maskCanvas.width !== width || maskCanvas.height !== height) {
    maskCanvas.width = width;
    maskCanvas.height = height;
    maskImageData = null;
  }
  if (!maskImageData) {
    maskImageData = maskContext.createImageData(width, height);
    const init = maskImageData.data;
    for (let i = 0; i < init.length; i += 4) {
      init[i] = 255;
      init[i + 1] = 255;
      init[i + 2] = 255;
      init[i + 3] = 255;
    }
  }
  const data = maskImageData.data;
  for (let i = 0; i < values.length; i += 1) {
    data[i * 4 + 3] = Math.round(smoothstep(0.35, 0.72, values[i]) * 255);
  }
  maskContext.putImageData(maskImageData, 0, 0);
}

function drawForegroundPerson() {
  if (!maskAvailable || !lastMask || !el.occlusionToggle.checked) return;
  const width = stageWidth;
  const height = stageHeight;
  personCanvasContext.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  personCanvasContext.clearRect(0, 0, width, height);
  drawCover(personCanvasContext, el.video, el.video.videoWidth, el.video.videoHeight, width, height);
  personCanvasContext.globalCompositeOperation = 'destination-in';
  drawCover(personCanvasContext, maskCanvas, maskCanvas.width, maskCanvas.height, width, height);
  personCanvasContext.globalCompositeOperation = 'source-over';
}

// ---------------------------------
// MediaPipe model and camera lifecycle
// ---------------------------------
let visionPromise = null;
function getVisionRuntime() {
  if (!visionPromise) visionPromise = FilesetResolver.forVisionTasks(WASM_URL);
  return visionPromise;
}

async function loadHandModel() {
  if (handLandmarker) return;
  const vision = await getVisionRuntime();
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: HAND_MODEL_URL },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.48,
    minHandPresenceConfidence: 0.48,
    minTrackingConfidence: 0.45,
  });
}

async function loadPoseModel() {
  if (poseLandmarker) return;
  const vision = await getVisionRuntime();
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: POSE_MODEL_URL },
    runningMode: 'VIDEO',
    numPoses: 1,
    outputSegmentationMasks: true,
    minPoseDetectionConfidence: 0.42,
    minPosePresenceConfidence: 0.42,
    minTrackingConfidence: 0.4,
  });
}

async function loadModels() {
  if (modelsReady) return;
  if (modelLoadPromise) return modelLoadPromise;

  modelLoadPromise = (async () => {
    const wantsPose = el.occlusionToggle.checked;
    setModelStatus(wantsPose ? 'Loading hand + body AI models…' : 'Loading hand tracking (performance mode)…');
    try {
      // Hand tracking always loads. Body segmentation is optional and only
      // loaded when occlusion is enabled, because pose inference is the
      // heaviest runtime cost on phones.
      const [handResult, poseResult] = await Promise.allSettled([
        loadHandModel(),
        wantsPose ? loadPoseModel() : Promise.resolve(),
      ]);

      if (handResult.status === 'rejected') {
        console.warn('Hand model failed to load:', handResult.reason);
      }
      if (wantsPose && poseResult.status === 'rejected') {
        console.warn('Pose model failed to load; continuing without body occlusion:', poseResult.reason);
      }

      // Treat model loading as complete even if both downloads fail. The
      // camera and ambient 3D preview can still run and reveal the problem.
      modelsReady = true;
      if (handLandmarker && poseLandmarker) {
        setModelStatus('AI models ready · hand tracking + body occlusion active', 'ready');
      } else if (handLandmarker) {
        setModelStatus(wantsPose
          ? 'Hand tracking ready · body occlusion unavailable; 3D effects still work'
          : 'Hand tracking ready · performance mode (body occlusion off)', 'ready');
      } else if (poseLandmarker) {
        setModelStatus('Body tracking ready · hand gesture model unavailable', 'ready');
      } else {
        setModelStatus('AI models unavailable · ambient 3D preview is active; check internet and refresh', 'error');
      }
    } catch (error) {
      // A CDN/WASM download failure must not prevent the camera + 3D preview.
      modelsReady = true;
      console.warn('MediaPipe runtime could not initialize:', error);
      setModelStatus(`AI runtime unavailable · 3D preview active; ${error.message || 'check internet and refresh'}`, 'error');
    }
  })();

  try {
    await modelLoadPromise;
  } catch (error) {
    modelLoadPromise = null;
    setModelStatus(`Could not load AI models: ${error.message || 'network error'}`, 'error');
    throw error;
  }
}

async function startCamera() {
  if (cameraRunning) {
    stopCamera();
    return;
  }
  el.startButton.disabled = true;
  el.startButton.textContent = 'Opening camera…';
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API is unavailable. Open this app on localhost or an HTTPS website.');
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: cameraFacing },
        width: { ideal: isMobileDevice ? 960 : 1280 },
        height: { ideal: isMobileDevice ? 540 : 720 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    el.video.srcObject = cameraStream;
    await el.video.play();
    await waitForVideoDimensions();
    resizeStage();
    await loadModels();
    cameraRunning = true;
    lastMask = null;
    maskAvailable = false;
    lastInferenceAt = 0;
    lastVideoTime = -1;
    activeGesture = 'none';
    candidateGesture = 'none';
    candidateFrames = 0;
    lastHands = [];
    el.threeCanvas.style.opacity = '1';
    el.personCanvas.style.opacity = '0';
    el.stageMessage.classList.add('hidden');
    el.cameraStatus.classList.add('on');
    el.cameraStatus.querySelector('span').textContent = 'CAMERA LIVE';
    el.startButton.innerHTML = '<span>■</span> Stop camera';
    el.switchButton.disabled = false;
    el.mobileStart.innerHTML = '<span>■</span>';
    el.mobileStart.setAttribute('aria-label', 'Stop camera');
    el.mobileSwitch.disabled = false;
    document.body.classList.add('camera-on');
    setGestureUI('none');
    const trackingMessage = handLandmarker
      ? (poseLandmarker ? 'Tracking active · move your hands into view' : 'Hand tracking active · 3D effects visible; body occlusion is off')
      : (poseLandmarker
        ? 'Camera active · hand gesture model unavailable; ambient 3D effects are visible'
        : 'AI models unavailable · ambient 3D preview is active; check internet and refresh');
    setModelStatus(trackingMessage, handLandmarker || poseLandmarker ? 'ready' : 'error');
  } catch (error) {
    console.error(error);
    if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
    el.video.srcObject = null;
    const friendly = error.name === 'NotAllowedError'
      ? 'Camera permission was blocked. Allow camera access in your browser settings.'
      : error.name === 'NotFoundError'
        ? 'No camera was found on this device.'
        : error.message || 'Unable to start camera.';
    setModelStatus(friendly, 'error');
    el.stageMessage.classList.remove('hidden');
    el.stageMessage.querySelector('strong').textContent = 'Camera could not start';
    el.stageMessage.querySelector('span').textContent = friendly;
  } finally {
    el.startButton.disabled = false;
    if (!cameraRunning) el.startButton.innerHTML = '<span>▶</span> Start camera';
  }
}

function waitForVideoDimensions() {
  if (el.video.videoWidth > 0 && el.video.videoHeight > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Camera did not provide a video stream in time.')), 8000);
    el.video.addEventListener('loadedmetadata', () => {
      clearTimeout(timeout);
      resolve();
    }, { once: true });
  });
}

function stopCamera() {
  cameraRunning = false;
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  el.video.pause();
  el.video.srcObject = null;
  personCanvasContext.clearRect(0, 0, el.personCanvas.width, el.personCanvas.height);
  el.personCanvas.style.opacity = '0';
  el.threeCanvas.style.opacity = '0';
  el.stageMessage.classList.remove('hidden');
  el.stageMessage.querySelector('strong').textContent = 'Ready when you are';
  el.stageMessage.querySelector('span').textContent = 'Start camera to enter the fantasy realm.';
  el.cameraStatus.classList.remove('on');
  el.cameraStatus.querySelector('span').textContent = 'CAMERA OFF';
  el.startButton.innerHTML = '<span>▶</span> Start camera';
  el.switchButton.disabled = true;
  el.mobileStart.innerHTML = '<span>▶</span> Start';
  el.mobileStart.setAttribute('aria-label', 'Start camera');
  el.mobileSwitch.disabled = true;
  document.body.classList.remove('camera-on');
  el.fpsValue.textContent = '--';
  lastMask = null;
  maskAvailable = false;
  lastHands = [];
  activeGesture = 'none';
  setGestureUI('none');
  setModelStatus(modelsReady ? 'AI models ready · camera stopped' : 'AI models will load when camera starts.');
}

async function switchCamera() {
  if (!cameraRunning) return;
  cameraFacing = cameraFacing === 'user' ? 'environment' : 'user';
  stopCamera();
  await startCamera();
}

function resizeStage() {
  const rect = el.stage.getBoundingClientRect();
  stageWidth = Math.max(1, rect.width);
  stageHeight = Math.max(1, rect.height);
  pixelRatio = Math.min(window.devicePixelRatio || 1, getQualityPixelRatio());
  camera.aspect = stageWidth / stageHeight;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(stageWidth, stageHeight, false);
  el.personCanvas.width = Math.round(stageWidth * pixelRatio);
  el.personCanvas.height = Math.round(stageHeight * pixelRatio);
  el.personCanvas.style.width = `${stageWidth}px`;
  el.personCanvas.style.height = `${stageHeight}px`;
  personCanvasContext.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
}

function getQualityPixelRatio() {
  if (el.qualitySelect.value === 'high') return isMobileDevice ? 1.5 : 2;
  if (el.qualitySelect.value === 'balanced') return 1;
  return isMobileDevice ? 1 : 1.5;
}

// ---------------------------------
// UI events
// ---------------------------------
el.startButton.addEventListener('click', startCamera);
el.switchButton.addEventListener('click', switchCamera);
el.mirrorButton.addEventListener('click', () => {
  const mirrored = el.stage.classList.toggle('mirrored');
  el.mirrorButton.setAttribute('aria-pressed', String(mirrored));
  el.mirrorButton.style.color = mirrored ? '#d7b9ff' : '#e5dcfa';
});
el.fullscreenButton.addEventListener('click', async () => {
  try {
    if (!document.fullscreenElement) await el.stage.requestFullscreen();
    else await document.exitFullscreen();
  } catch (error) {
    console.warn('Fullscreen not available:', error);
  }
});
el.intensityRange.addEventListener('input', () => {
  intensity = Number(el.intensityRange.value) / 75;
  el.intensityValue.textContent = `${el.intensityRange.value}%`;
});
el.qualitySelect.addEventListener('change', resizeStage);
el.occlusionToggle.addEventListener('change', async () => {
  // Toggling occlusion only controls the foreground cut-out. Never hide the
  // Three.js layer just because a segmentation mask is not available yet.
  el.personCanvas.style.opacity = el.occlusionToggle.checked && maskAvailable && cameraRunning ? '1' : '0';
  el.threeCanvas.style.opacity = cameraRunning ? '1' : '0';

  // Load the pose/segmentation model on demand. On phones it is off by
  // default so the heavier pose inference does not run unless requested.
  if (el.occlusionToggle.checked && !poseLandmarker) {
    try {
      setModelStatus('Loading body segmentation…');
      await loadPoseModel();
      setModelStatus('Body occlusion active', 'ready');
    } catch (error) {
      console.warn('Pose model failed to load:', error);
      el.occlusionToggle.checked = false;
      el.personCanvas.style.opacity = '0';
      setModelStatus('Body occlusion unavailable · effects still work', 'error');
    }
  }
});
el.ambientToggle.addEventListener('change', () => { ambientEnabled = el.ambientToggle.checked; });

// Mobile bottom-sheet settings
const isMobile = () => window.matchMedia('(max-width: 700px)').matches;
function openSheet() {
  if (!isMobile()) return;
  el.controlPanel.classList.add('open');
  el.sheetBackdrop.hidden = false;
  document.body.classList.add('sheet-open');
}
function closeSheet() {
  el.controlPanel.classList.remove('open');
  el.sheetBackdrop.hidden = true;
  document.body.classList.remove('sheet-open');
}
el.mobileSettings.addEventListener('click', openSheet);
el.sheetClose.addEventListener('click', closeSheet);
el.sheetBackdrop.addEventListener('click', closeSheet);
el.mobileStart.addEventListener('click', () => (cameraRunning ? stopCamera() : startCamera()));
el.mobileSwitch.addEventListener('click', switchCamera);
el.mobileMirror.addEventListener('click', () => el.mirrorButton.click());
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') closeSheet();
});
// Keep the sheet closed when resizing back to desktop.
window.addEventListener('resize', () => { if (!isMobile()) closeSheet(); });
// Dismiss the sheet once the camera is running from the dock, so the preview is visible.
window.addEventListener('resize', resizeStage);

// PWA install prompt
let deferredInstallPrompt = null;
window.addEventListener('beforeinstallprompt', (event) => {
  event.preventDefault();
  deferredInstallPrompt = event;
  el.installButton.hidden = false;
});
el.installButton.addEventListener('click', async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  el.installButton.hidden = true;
});
window.addEventListener('appinstalled', () => {
  el.installButton.hidden = true;
  deferredInstallPrompt = null;
});

const resizeObserver = new ResizeObserver(resizeStage);
resizeObserver.observe(el.stage);
window.addEventListener('orientationchange', () => setTimeout(resizeStage, 250));
document.addEventListener('visibilitychange', () => {
  pageVisible = !document.hidden;
  if (pageVisible) animate.lastTime = performance.now();
});
resizeStage();
el.stage.classList.add('mirrored');

// Phones default to a lighter profile: body segmentation and ambient
// particles can be enabled from settings when the device can handle them.
if (isMobileDevice) {
  el.occlusionToggle.checked = false;
  el.ambientToggle.checked = false;
  ambientEnabled = false;
  el.personCanvas.style.opacity = '0';
}

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  });
}
