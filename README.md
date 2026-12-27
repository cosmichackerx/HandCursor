<div align="center">

<img src="docs/logo.png" width="110" alt="HandCursor logo">

# HandCursor: hand gesture mouse control for Windows

**Point to move. Pinch to click. All you need is a webcam or an Android phone.**

[![Build](https://github.com/cosmichackerx/HandCursor/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/cosmichackerx/HandCursor/actions/workflows/build.yml)
[![Latest release](https://img.shields.io/github/v/release/cosmichackerx/HandCursor)](https://github.com/cosmichackerx/HandCursor/releases/latest)
[![MIT license](https://img.shields.io/github/license/cosmichackerx/HandCursor)](LICENSE)

[**Download for Windows**](https://github.com/cosmichackerx/HandCursor/releases/latest) · [Gestures](#-gestures) · [How it works](#-how-it-works) · [AI Lab](#-ai-lab-teach-it-your-own-signs) · [Project report](#-project-report-slides-and-viva) · [Screenshots](#-screenshots) · [FAQ](#-faq) · [اردو](docs/README.ur.md)

<img src="docs/demo.gif" width="760" alt="HandCursor recognising a hand as it points, pinches to click, right-clicks, scrolls, moves a window and uses its own trained signs in the AI Lab">

</div>

HandCursor is a free, open-source virtual mouse and keyboard. Move the cursor, click, drag, scroll, switch windows and type in any app, all without touching the mouse. Hand tracking runs on your PC, so no video leaves it. Built with Python, Google MediaPipe and OpenCV.

<div align="center">

<img src="docs/project/en/images/infographic-en.png" width="620" alt="HandCursor at a glance: 21 hand points, 9 gestures, PEAS, four kinds of AI and test results">

</div>

## 🚀 Quick Start

You need Windows 10 or 11 and a webcam, or an Android phone and its USB cable.

### Download the app

Get one of these from the [latest release](https://github.com/cosmichackerx/HandCursor/releases/latest). Python isn't needed.

| Download | How to run it |
|---|---|
| **HandCursor-portable.exe** | A single file. Put it in its own folder and run it. Your settings and signs are saved beside it. |
| **HandCursor-windows-x64.zip** | Extract it, open the **HandCursor** folder and run **HandCursor.exe**. It starts faster and includes the project documents. |

The app isn't code-signed, so Windows may show "Windows protected your PC". If you trust the download, choose **More info**, then **Run anyway**.

### Or run it from source

This needs [Python](https://www.python.org/downloads/). HandCursor is developed and tested on Python 3.15.

```powershell
git clone https://github.com/cosmichackerx/HandCursor.git
cd HandCursor
py -3.15 -m pip install -r requirements.txt
py -3.15 main.py
```

After the first time, you can double-click **`run.bat`**.

### Use it
- Press **Start**, or **Ctrl + Alt + H** from any app, to start or stop tracking.
- Open **Practice** to try every gesture on a target.
- Settings live in tabs, apply right away and save by themselves. **Cursor feel** on the Home tab has three presets.
- **Alter Cam** uses an Android phone as the camera through its USB cable, for PCs without one. The tab lists the steps. Android 12 or newer needs no app on the phone; older phones use the IP Webcam app. The first time, the tab downloads 11 MB from the official [scrcpy](https://github.com/Genymobile/scrcpy) release into `tools/`.
- **AI Lab** teaches HandCursor your own hand signs. See [below](#-ai-lab-teach-it-your-own-signs).
- **Mini view** shows a small always-on-top camera window while you work in other apps.
- Minimizing sends HandCursor to the **system tray**, where it keeps running. You can turn this off in **General**.

---

## 🧠 Features at a glance

```mermaid
mindmap
  root((HandCursor))
    Mouse
      Move
      Click and double-click
      Right click
      Drag
      Scroll
    Windows
      Move a window
      Minimize
      Show all windows
    Keyboard
      Two-hand touch typing
      One-hand palm and pinch
      Shortcuts like Ctrl+C
    Camera
      PC webcam
      Android phone over USB
    AI Lab
      Teach your own signs
      Accuracy and confusion matrix
      Rules you can follow
    App
      Practice tab
      Live settings
      Light and dark themes
      System tray
      Global shortcut
```

---

## 🎯 Gestures

| Gesture | Visual | Action | How to Perform |
|---|---|---|---|
| **Move Cursor** | ☝️ | **Smooth Cursor Glide** | Point your index finger. Move slowly for precision, quickly to cross the screen. The cursor rests when your hand does. |
| **Move Window** | ✊ → 🖐️ | **Move the App Window Under the Cursor** | Point at a window, close all fingers into a fist, move your hand, then open it to release. |
| **Show Open Windows** | 👐 | **Windows Task View** | Hold both hands open and visible for four consecutive frames to show windows on the current desktop. |
| **Minimize Window** | 🖐️ ↓ | **Minimize the Foreground Window** | Hold your palm open, then make a deliberate downward swipe. |
| **Left Click** | 🤏 | **Left Click** | Touch your thumb to your index fingertip, then let go. Pinch twice to double-click. |
| **Drag** | 🤏 → move | **Drag, Select Text, Move Files** | Pinch, keep holding, move your hand, then let go to drop. |
| **Right Click** | ✌️ | **Right Click (Context Menu)** | While pointing, raise your middle finger next to your index finger. |
| **Scroll** | Three fingers | **Scroll Up or Down** | Raise index, middle and ring fingers, then move your hand up or down. Further from where you started is faster. |
| **Virtual Keyboard** | ✋ ↑ | **Semi-Transparent On-Screen Keyboard** | Raise an open hand straight up from low in the camera view. Full details below. |

---

## ⚙️ How it works

Each camera frame goes through the same steps, about 30 times a second:

```mermaid
flowchart LR
    A[PC webcam] --> C[Newest frame]
    B[Android phone<br/>over USB] --> C
    C --> D[Find the hand<br/>MediaPipe, 21 points]
    D --> E[Recognise<br/>the gesture]
    E --> F[Smooth the<br/>movement]
    F --> G[Move, click, scroll<br/>or type in Windows]
    D --> H[Live preview]
```

When a hand is in view, the first match below wins. That order is what stops a click from turning into something else halfway through:

```mermaid
flowchart TD
    S([Hand in view]) --> K{Keyboard open?}
    K -- Yes --> K1[Type]
    K -- No --> T{Both hands open?}
    T -- Yes --> T1[Show all windows]
    T -- No --> P{Thumb and index touching?}
    P -- Yes --> P1[Left click, or drag while held]
    P -- No --> O{Open hand?}
    O -- "Swipe down" --> O1[Minimize window]
    O -- "Hold still" --> O2[Rest the cursor]
    O -- No --> F{Fist?}
    F -- Yes --> F1[Move window]
    F -- No --> R{Three fingers up?}
    R -- Yes --> R1[Scroll]
    R -- No --> W{Two fingers up?}
    W -- Yes --> W1[Right click]
    W -- No --> M[Move cursor]
```

---

## 🤖 HandCursor as an AI agent

HandCursor is a **model-based reflex agent**: it follows condition-action rules, and remembers earlier frames, such as a held pinch or a window being moved.

| PEAS | In HandCursor |
|---|---|
| **Performance** | Right gesture, few accidental clicks, smooth cursor, fast response |
| **Environment** | Hands, light, background and the Windows desktop |
| **Actuators** | Mouse, keys, scrolling and window control |
| **Sensors** | Webcam or Android phone camera |

![HandCursor as a model-based reflex agent](docs/project/en/images/agent-en.png)

It combines four kinds of AI: **deep learning** finds the hand (Google's MediaPipe), **rules** name the gestures, **supervised learning** adds your own signs, and **random search** tunes the on-screen keyboard.

---

## 📚 Project report, slides and viva

Documents about the whole project, in English and Urdu:

| Document | English | اردو |
|---|---|---|
| Report, with PEAS | [PDF](docs/project/en/HandCursor-Report-EN.pdf) | [PDF](docs/project/ur/HandCursor-Report-UR.pdf) |
| 38 viva questions and answers | [PDF](docs/project/en/HandCursor-Viva-EN.pdf) | [PDF](docs/project/ur/HandCursor-Viva-UR.pdf) |
| Presentation, with speaker notes | [PowerPoint](docs/project/en/HandCursor-Slides-EN.pptx) · [PDF](docs/project/en/HandCursor-Slides-EN.pdf) | [PowerPoint](docs/project/ur/HandCursor-Slides-UR.pptx) · [PDF](docs/project/ur/HandCursor-Slides-UR.pdf) |
| Mind map, flowcharts and infographic | [Images](docs/project/en/images) | [تصاویر](docs/project/ur/images) |
| README | This page | [اردو README](docs/README.ur.md) |

---

## 📸 Screenshots

| Gestures | Practice |
|---|---|
| ![The Gestures tab, listing every gesture with an on/off switch](docs/gestures.png) | ![The Practice tab, showing the drag exercise](docs/practice.png) |
| **Cursor** | **Keyboard** |
| ![The Cursor tab, with speed, steadiness and pinch settings](docs/cursor.png) | ![The Keyboard tab, with typing style and opening settings](docs/keyboard-settings.png) |
| **Camera** | **Alter Cam** |
| ![The Camera tab, with device and detection settings](docs/camera.png) | ![The Alter Cam tab, with the steps for connecting a phone](docs/alter-cam.png) |
| **General** | **Home, light theme** |
| ![The General tab, with theme, start-up and tray settings](docs/general.png) | ![The Home tab in the light theme, following an open hand](docs/home-light.png) |
| **AI Lab** | |
| ![The AI Lab tab, naming a sign and showing the rules behind the answer](docs/ai-lab.png) | |

The hand in the pictures and the animation is a drawing, used in place of a camera image.

---

## 🧪 AI Lab: teach it your own signs

Record a hand sign, train a small neural network on it, and choose what it does: volume, media keys, slides, zoom, copy, paste and more.

1. Open **AI Lab** and record your **everyday hand** three times: point, pinch, scroll and make a fist as usual. This teaches the network what should trigger nothing.
2. Add a sign, choose its action, and record it three times. Move your hand a little while it records.
3. Press **Train**. Training runs on your PC and takes a few seconds.

Hold a trained sign for about a third of a second to use it. Volume keeps changing while you hold. A sign that looks like a gesture HandCursor already uses is turned down, so the two can't clash.

```mermaid
flowchart LR
    A[21 hand points] --> B[46 features<br/>no position or size]
    B --> C[Hidden layer<br/>32 ReLU units]
    C --> D[Softmax<br/>one chance per sign]
    D --> E{Sure enough and<br/>like its examples?}
    E -- No --> F[Everyday hand:<br/>do nothing]
    E -- Yes --> G{Held steady?}
    G -- Yes --> H[Do the action]
```

- **Supervised learning, from scratch.** The network, backpropagation and the Adam optimizer are written in NumPy in `core/sign_model.py`. Google's MediaPipe model still finds the hand.
- **Honest testing.** Frames of one recording are nearly the same, so whole recordings are held out for testing. The tab shows accuracy, recall, precision and a confusion matrix.
- **A rule-based rival.** `core/sign_rules.py` names five common signs by forward chaining over IF-THEN rules. The tab shows its reasoning and compares its accuracy with the network's.
- **Private.** Only hand points are saved, in the `my_signs` folder beside your settings. No pictures are kept.

---

## ⌨️ Virtual Keyboard

![The on-screen keyboard, with the F and J keys lit under two fingertips](docs/keyboard.png)

Type into any app without touching the laptop. The keyboard floats over your work and never takes focus, so text goes to the window you were already using.

**Open it** by starting with a hand low in the camera view, palm open, and raising it straight up. **Close it** by lowering your hands out of view or pressing **✕**. It also closes after 2.5 seconds without a hand.

Choose a style in the **Keyboard** tab.

### Two-hand touch typing (default)

See-through hands on the keyboard show where your fingers are. Hold your hands upright with your palms facing the camera, like touching a screen in the air.

| Action | How |
|---|---|
| **Aim** | Hover a fingertip over a key. Keys under your fingertips light up. |
| **Press** | Bend that one finger down and back, taking about a quarter of a second. Its ring fills as it nears a press, then the key flashes and clicks. |
| **Space** | Pinch thumb to index fingertip, on either hand. |
| **Repeat** | Keep the finger bent on ⌫, Del, Space or an arrow key. |

One hand works too. Very quick taps can fall between camera frames, and two hands track more slowly than one, so a deliberate rhythm is more accurate than speed.

### One-hand palm and pinch

| Action | How |
|---|---|
| **Choose a row** | Move your hand up or down. |
| **Choose a column** | Move your hand left or right. |
| **Press the highlighted key** | Touch your thumb to your index fingertip. The highlighted key is locked while you pinch. |
| **Repeat** | Keep pinching on ⌫, Del, Space or an arrow key. |

### Both modes

- **Shift, Ctrl and Alt:** tap for the next key only, or tap twice quickly to lock until you tap again. In touch mode you can also hold one down with a bent finger and tap other keys, like Ctrl+C on a real keyboard. Shortcuts are sent as one unit, so a modifier can't get stuck.
- **Caps** stays on, and **?123** switches to symbols.
- **Automatic placement:** the keyboard finds your text cursor and slides to the top or bottom of the screen to stay clear of it. If an app hides its cursor, it uses the mouse position instead.
- While the keyboard is open, your hands control only the keyboard: the cursor stays still and clicks are off.
- Keep your whole hand in view, because the tracker ignores a partly visible hand.
- Turn the feature off in the **Gestures** tab, and the key sound in the **Keyboard** tab.
- Windows blocks typing into apps running as administrator unless HandCursor also runs as administrator.
- The **Keyboard** tab also sets the opacity, how far the hand must rise, and when the keyboard closes by itself.

### Virtual typing world

`tests/virtual_world/hand_world.py` simulates hands typing on a slow, noisy webcam. `python scripts/learn_touch_typing.py` searches for the best tap settings there, scores them on phrases it never trained on, and saves them to `assets/touch_tuning.json`, which the app loads at startup. These results come from simulated hands, so real accuracy may differ.

---

## 🎛️ Technical Highlights & Engineering Features

- **Aim Protection**: The cursor stops as soon as your fingers start closing, and a click lands where you were aiming before they moved. After a click it carries on from the same spot.
- **Trackpad-Style Movement**: Cursor speed follows hand speed. To tie each hand position to a fixed screen position instead, choose **Cursor → Style → Direct**.
- **Pinch Reach**: The Cursor tab has a live bar showing how close your fingers are to a click. Lower the setting if clicks happen by accident; raise it if pinches are missed.
- **Power Saving**: With no hand in view for five seconds, detection slows down until one appears.
- **Jitter Leash**: Small tremors inside a short leash move nothing, and real movement starts without a jump.
- **Hand Candidate Filtering**: Tracks up to two validated hands for two-hand gestures, ranking candidates by palm scale, bounding-box size, confidence, and temporal consistency.
- **Sticky Hand Lock**: Once you start moving the cursor, the temporal centroid tracker locks onto your hand, preventing tracking from hopping to other people entering the room.
- **Distance-Invariant Scale-Normalized Pinch**: Automatically normalizes pinch distance against palm geometry (`dist(WRIST, MIDDLE_MCP)`), ensuring clicks trigger consistently whether you sit 30cm or 2 meters from the camera.
- **Active ROI Interaction Margins**: Comfortable central bounding box (15% margin) enables reaching all 4 monitor corners without stretching your arm outside the camera frame.
- **Newest-Frame Camera Thread**: The webcam is read on its own thread, so tracking always works on the latest frame. The preview is drawn only while the Home tab or mini view is visible.
- **Low-Light Noise Control**: Applies only mild enhancement in very dark frames to avoid amplifying fabric texture and sensor noise.
- **Native Win32 Low Latency**: Utilizes direct Windows OS API calls via ctypes for near-instant cursor response.
- **Gesture Confirmation & Safe Window Moves**: Click, grab, and release gestures require stable consecutive frames. False gesture changes cannot click during an active drag, and popup menus or HandCursor's own windows are not moved.
- **False-Hand Rejection**: Confidence limits, landmark-shape checks and stable reacquisition reduce detections on faces, clothing and background objects. Adjust the limits in the **Camera** tab. During a grab, brief dropouts keep the grip before timing out safely.
- **Two-Hand Task View**: Holding both validated hands open for four consecutive frames sends Windows `Win+Tab` once, showing open windows on the current desktop; closing either hand rearms it.

---

## 📁 Project Architecture

```
HandCursor/
├── main.py                  # Application entry point
├── config.py                # Settings persistence (JSON)
├── run.bat                  # One-click Windows launcher
├── run.ps1                  # PowerShell launcher
├── requirements.txt         # Dependency declarations
├── core/
│   ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper with closest-hand isolation
│   ├── gesture_engine.py    # Move, drag, click gestures with aim protection
│   ├── cursor_controller.py # Native Win32 cursor, click & key actions
│   ├── camera.py            # Webcam thread that keeps only the newest frame
│   ├── phone_camera.py      # Phone camera over USB
│   ├── pointer_motion.py    # Hand movement to cursor movement
│   ├── smoothing.py         # 1 Euro filter
│   ├── window_mover.py      # Steps for moving a window
│   ├── flicker_logger.py    # Local diagnostics report
│   ├── sign_model.py        # Trainable neural network for your own signs
│   ├── sign_rules.py        # Expert system: IF-THEN rules and forward chaining
│   ├── signs.py             # Recording, storing and using your signs
│   ├── touch_typing.py      # Two-hand fingertip tap detection
│   ├── key_click.py         # Click sound
│   ├── hotkey.py            # Ctrl + Alt + H from any app
│   ├── focus_locator.py     # Finds the text cursor for keyboard placement
│   └── virtual_keyboard.py  # Raise detection, key selection & pinch presses
├── gui/
│   ├── app.py               # Window, tracking loop and mouse actions
│   ├── main_view.py         # Sidebar and the page for each tab
│   ├── alter_cam.py         # Alter Cam tab
│   ├── ai_lab.py            # AI Lab tab: record, train and inspect
│   ├── practice.py          # Guided gesture practice
│   ├── theme.py             # Colours, fonts and icons (light and dark)
│   ├── widgets.py           # Cards and setting rows
│   ├── keyboard_overlay.py  # Semi-transparent, focus-free keyboard window
│   ├── overlay.py           # Draggable mini view
│   └── tray.py              # System tray icon
├── assets/
│   ├── hand_landmarker.task # Offline Google MediaPipe model bundle
│   ├── key_click.wav        # Click sound
│   ├── touch_tuning.json    # Learned typing settings
│   └── icon.jpg             # App icon artwork
├── docs/                    # Pictures for this page and the Urdu README
│   └── project/             # Report, slides, viva and diagrams (English and Urdu)
├── .github/workflows/       # Automatic tests, builds and releases
├── scripts/                 # Typing trainer and gesture checks
└── tests/                   # Automated tests, with simulated hands
```

Run the tests with:

```powershell
py -3.15 -m unittest discover -s tests
```

---

## 🚢 Releases

GitHub Actions tests and builds every change. Pushing a version tag also publishes it:

```mermaid
flowchart LR
    A[Push to main] --> B[Run the tests]
    T[Push a tag<br/>such as v1.1.1] --> B
    B --> C[Build the zip and<br/>portable exe]
    C --> D[Start both apps<br/>to check they work]
    D --> E{Version tag?}
    E -- Yes --> F[Publish the release<br/>with exe, zip and checksums]
    E -- No --> G[Keep the build<br/>as an artifact]
```

```powershell
git tag -a v1.1.1 -m "What's new in this version"
git push origin v1.1.1
```

---

## ❓ FAQ

**Do I need special hardware?** No. Any webcam should work, or an Android phone on a USB cable.

**Do I need Python?** Not for the [download](https://github.com/cosmichackerx/HandCursor/releases/latest). You need it only to run the source code.

**Is my camera video uploaded?** No. Hand tracking runs on your PC. The only thing HandCursor downloads is the phone camera tool, if you choose to set up Alter Cam.

**Does it work on macOS or Linux?** Not yet. It uses Windows features to move the mouse and type.

**Clicks happen by accident, or get missed?** Adjust **Pinch reach** in the **Cursor** tab. The live bar shows how close your fingers are to a click.

## 🤝 Contributing

Bug reports, ideas and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). If HandCursor is useful to you, a ⭐ helps other people find it.

## 🙏 Credits

- `assets/hand_landmarker.task` is Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) hand model.
- Alter Cam's direct connection uses [scrcpy](https://github.com/Genymobile/scrcpy), downloaded separately when you set it up.

## 📄 License

HandCursor is available under the [MIT License](LICENSE).
