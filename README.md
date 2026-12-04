# FANTASY AR · Gesture Studio

A browser-based, real-time 3D AR gesture filter built with Three.js, WebGL, MediaPipe Tasks Vision, and Vite.

**Live demo:** https://hand-gesture-liart.vercel.app

## What is included

- Live camera preview with front/rear camera switching where the device exposes both cameras.
- 3D fantasy particles and geometry rendered with Three.js.
- Two-hand heart detection plus six single-hand gestures: finger-heart, open palm, fist, peace, rock, and thumbs up.
- Person segmentation. The camera image is composited twice: the 3D scene is drawn over the background video, then the segmented person is drawn over the 3D layer. This creates a real foreground cut-out so effects appear behind the person's silhouette.
- Responsive layout for laptop and phone screens.
- Intensity, render-quality, mirror, ambient-particle, and occlusion controls.

## Requirements

- Node.js 20.19+ or 22.12+ recommended.
- npm (installed with Node.js).
- A modern browser with camera permission and WebGL support. Chrome or Edge is recommended for the first run.
- Internet connection for the first model/WASM downloads. Camera frames are processed in the browser; the app does not upload the camera video to an application server.

## Run in VS Code

1. Extract this folder, then open `fantasy-ar-gesture-filter` in VS Code.
2. Open **Terminal → New Terminal**.
3. Install dependencies:

   ```bash
   npm install
   ```

4. Start the development server:

   ```bash
   npm run dev
   ```

5. Open the local URL shown by Vite, usually `http://localhost:5173`.
6. Press **Start camera**, allow camera access, and wait for the AI models to finish loading.
7. Hold a gesture in front of the camera. The effect name appears in the bottom-left of the preview.

To create a production build:

```bash
npm run build
```

The deployable files are written to `dist/`.

## Use on a phone

Camera access on phones normally requires a secure context (HTTPS). `localhost` is treated as secure on the same device, but opening a plain `http://192.168.x.x:5173` LAN address from a phone usually is not.

For phone testing, deploy the `dist/` folder to an HTTPS host such as Vercel, Netlify, or another static host. Alternatively, use a trusted HTTPS development tunnel. Open the HTTPS URL on the phone, grant camera permission, then tap **Start camera**. On supported phones, **Flip camera** switches between the selfie and rear cameras.

## Gesture guide

| Gesture | Expected hand shape | 3D response |
|---|---|---|
| Heart | Both index fingertips meet and both thumb tips meet | Floating 3D hearts bloom around the center of the hands |
| Finger-heart | Thumb and index fingertips pinch together | Small hearts and sparkles rise from the hand |
| Open palm | Fingers spread and palm faces camera | Cyan energy pulse, expanding rings, and particles |
| Fist | Fingers folded into a fist | Warm shockwave and outward sparks |
| Peace | Index and middle fingers raised | Blue star/butterfly-like crystal particles |
| Rock | Index and pinky raised | Violet arcane sparks and short lightning strokes |
| Thumbs up | Thumb raised, other fingers folded | Golden stars and a blessing ring |

Hand tracking is landmark-based, not a perfect semantic classifier. Hand rotation, camera angle, low light, fingers crossing, and different hand poses can affect recognition. Keep the hand fully visible and hold the pose briefly. Gestures are stabilized across several frames to reduce flicker.

## PWA & mobile

The app is installable as a Progressive Web App:

- `public/manifest.json` declares the app name, colors, orientation, and 192/512 PNG + maskable icons.
- `public/sw.js` pre-caches the app shell and uses stale-while-revalidate for local assets, so repeat launches are fast and work offline once the models are cached.
- An **Install app** button appears in the header when the browser fires `beforeinstallprompt`.

On phones (screens ≤ 700px) the UI switches to a camera-first layout:

- The preview uses a portrait stage and a floating bottom dock with **Start / Flip / Mirror / Settings**.
- Settings open in a swipe-style bottom sheet with a backdrop; tap the backdrop, the ✕ button, or press Escape to close.
- Touch targets are at least 44–48px, the gesture guide scrolls horizontally, and safe-area insets keep controls clear of notches and home indicators.
- Apple standalone metadata and `apple-touch-icon` are included for iOS home-screen installs.

> Camera access still requires HTTPS (or `localhost`). Deploy the `dist/` folder to any HTTPS static host to install it on a phone.

## How the depth effect works

This is a 2.5D camera composite with genuinely 3D objects:

1. The original camera feed is the base layer.
2. Three.js renders 3D meshes, rings, and particles with perspective and depth.
3. MediaPipe Pose Landmarker produces a person segmentation mask.
4. The camera feed is drawn a second time, clipped to the person mask, and placed above the Three.js layer.

As a result, the effects appear behind the person and are hidden by the person's silhouette. The first version does not estimate a full metric depth map of the room or reconstruct the person's 3D body. Occlusion quality depends on the segmentation mask and lighting.

## Project structure

```text
fantasy-ar-gesture-filter/
├── index.html
├── package.json
├── README.md
└── src/
    ├── main.js
    └── style.css
```

## Troubleshooting

**The browser says camera access is unavailable**

- Use `http://localhost:5173` on the same computer, or an HTTPS deployment on a phone.
- Allow the browser's camera permission and check that another app is not holding the camera.
- If you have multiple cameras, check the browser/site permission settings.

**The camera starts but no 3D effects appear**

- Wait for both AI models to finish loading. The first download can take a little while.
- Stand back enough for your shoulders and hands to be visible.
- Make sure the **3D depth & occlusion** switch is on. The Three.js layer is intentionally hidden until a person mask is available, to avoid showing effects in front of the subject by mistake.
- Try the **Balanced** render-quality setting on a slower phone.

**Gestures are not detected reliably**

- Improve front lighting and keep the hand inside the camera frame.
- Avoid fingers overlapping each other.
- Try a more direct palm-facing-camera pose and hold it briefly.
- The Heart gesture is a two-hand shape: bring both index fingertips together and both thumb tips together.

**The page is slow**

- Select **Balanced** quality and lower particle intensity.
- Close other camera/video tabs.
- Mobile browser performance varies by device. This starter uses synchronous browser inference at a limited cadence to keep latency manageable.

## Privacy note

The camera video and vision inference run in the browser. The application does not send camera frames to an application backend. The WASM runtime and model files are downloaded from jsDelivr and Google-hosted model storage. MediaPipe Tasks may send usage/diagnostic metrics as described in Google's package privacy notice. Review the applicable privacy notices before distributing this app to other people.


## Troubleshooting effects not visible

The Three.js canvas stays visible once the camera starts. Hand gestures and body segmentation load independently, so a segmentation-model failure no longer hides all 3D effects. Check the model status below the settings panel and the browser developer console (F12) if a model cannot download.

If the AI model files cannot download, the camera can still open and display ambient 3D sparkles. Gesture-triggered effects require the hand model to load; body-overlap compositing requires the pose segmentation model.
