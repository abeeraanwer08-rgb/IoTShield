# How to record your own demo video

A plain guide for recording a 2 to 3 minute screen video of IoTShield with your own voice.

## 1. Get ready (10 minutes)

1. Start the app.
   - Windows: double-click `Start_IoTShield.bat` (Python 3.12 or 3.13 must be installed; see `WINDOWS.md`).
   - Other: `./run.sh`
2. Open <http://localhost:8501> in Chrome or Edge.
3. For clean counters on the Dashboard (optional): close the app, delete the file `logs/predictions.db`, start the app again. The Dashboard then starts at 0.
4. Have these files ready (in `data/demo/`):
   - `unseen_flows.csv` (900 flows with labels, shows accuracy)
   - `holdout_traffic.csv` (3,001 flows, the app's own demo file)
5. Clean up the screen:
   - Close other tabs and apps. Turn on Do Not Disturb so no pop-ups appear.
   - Press F11 for full screen, and set browser zoom to 100% or 110% so the text is readable.
   - Check the microphone. Record 5 seconds and play it back.

## 2. Choose a recorder

| Tool | How | Good for |
|---|---|---|
| Xbox Game Bar (Windows, built in) | Click the browser window, press `Win + Alt + R` to start and stop. File goes to `Videos/Captures`. | Easiest. Records one window with your voice. |
| PowerPoint | Insert, Screen Recording (or `Win + Shift + R`), select the browser area, record. The video lands on the slide. | Fastest to put into the deck. |
| OBS Studio (free) | Add "Window Capture" and your microphone, press Start Recording. | Most control, any computer. |
| Mac | `Cmd + Shift + 5`, choose Record Selected Portion, turn on the microphone. | Mac users |

Settings: 1080p or 720p, 30 fps, MP4. Record in one go if you can. Short mistakes are fine; you can say "sorry" and repeat the sentence, then trim later.

## 3. What to do and say (about 2 minutes 30)

Speak slowly. Move the mouse slowly and pause for two seconds after each click so viewers can see the result.

| Time | On screen | Say (in your own words) |
|---|---|---|
| 0:00 | Dashboard | "This is IoTShield, a small intrusion detector for IoT networks. It has five pages." |
| 0:10 | Click **Score 500 samples**. Wait for the counters. | "I score 500 flows the model has not trained on. Here are the counters, the recent alerts and the attack mix." |
| 0:30 | Click the **Detector info** tab | "The model is 74 KB, takes 0.34 milliseconds per flow, and the macro-F1 is 87.8 percent." |
| 0:45 | **Single prediction**: click **Malicious sample** | "Here is one attack flow. The card is red, it shows the attack class and a threat score near 1. The chart shows the class probabilities." |
| 1:05 | Click **Normal sample**, then **Malicious sample**, then **Explain prediction** | "A normal flow gives a green card. Explain shows which features pushed the score." Close the window. |
| 1:30 | **Bulk CSV**: click **Upload**. A **File Explorer** window opens. Go to the `data\demo` folder, choose `unseen_flows.csv`, click **Open**. | "Now a real file from my computer. These are 900 flows the model never saw. The app checks the columns, scores each row and compares with the labels in the file." Then point at the tiles: "745 flagged as threats, and the accuracy against the labels is 93.33 percent." |
| 2:00 | **Traffic replay**: press **Start**, wait about 8 seconds, then **Pause** | "This is like a gateway: flows arrive one by one and alerts appear live." |
| 2:20 | **Detection logs** | "Every prediction is saved. I can search, filter and export it." |
| 2:30 | Back to Dashboard or stop | "Thank you." |

If something fails, do not panic. Say "let me refresh" and press F5. Pages reload without losing the model.

### About the file you upload

- `unseen_flows.csv` has 900 flows (150 each of Benign, DDoS, DoS, Recon, Spoofing, Mirai) that were not in the 150,000 training sample. It has the true labels, so the app can show the accuracy (93.33 percent).
- `unseen_blind.csv` (1,200 flows) has no labels. If you upload it, the app scores it, and you compare with `unseen_blind_key.csv` afterwards. Use it if you want to show a blind test.
- Say honestly: the rows are new to the model but come from the same recording as the training data, so this is not a test on another network. Also, about 12 percent of benign flows were flagged by mistake (false alarms).
- The slide "Result of the file I uploaded" shows this result with a screenshot.

## 4. Check the video

Play the whole file once. Check: the voice is clear, text on screen is readable, no private tabs or notifications are visible, and the length is under 3 minutes. Trim the start and end if needed (Windows Clipchamp, Photos app, or QuickTime).

## 5. Put it in the slides

1. Open `IoTShield_Final_Presentation.pptx` and go to slide 28 ("Video of the app"). Slide 29 is only the technical appendix.
2. Delete the old video (click it, press Delete).
3. Insert, Video, This Device, choose your MP4.
4. Resize it to fit, then in the Playback tab choose Start: On Click.
5. Press `F5` and play the slide once to test, with sound on.

Keep the video file next to the `.pptx` when you move it to another computer, or save the deck in `.pptx` format (the video is stored inside).

## 6. Tips for talking

- Say what you are about to click, then click, then say what you see.
- Use simple words. Short sentences are fine.
- Say the weak spots yourself: Web and BruteForce are only about 58 percent, and the IAT feature makes 87.8 percent optimistic.
- Do one practice run first. The second take is usually the good one.
