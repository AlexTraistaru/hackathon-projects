# CodeQuest

**SIE 2026 · Team DarkVeb · 2nd place**

CodeQuest is an Android app for teams that share and delegate tasks. You can assign a task to a teammate, see who passed it on, and follow its progress until it is complete.

The app shows the delegation chain, task history, and notifications. It also lets you organize people into groups. The interface is in Romanian.

## How it works

- [Android app](app/) — Java and Room. The app encrypts task content before sending it to the server.
- [Server](server/) — Python, FastAPI, and SQLite. The server manages accounts, task assignments, and notifications.
- [Tests](server/tests/) — checks for login, delegation, task completion, and encryption.

## Run locally on Windows

Use Android Studio with JDK 17, Android SDK 36, and an emulator running Android 12 or later. For the server, use Python 3.12. The Gradle wrapper is included.

### 1. Start the server

Open PowerShell in this folder (`SIE-2026`). Run these commands on the first setup.

```powershell
cd server
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe create_tls.py --ip 10.0.2.2
Copy-Item .\tls\ca.crt ..\app\src\main\res\raw\ca.crt
.\.venv\Scripts\python.exe run_https.py
```

Keep the terminal open. To start the server again, run only the last command from `server/`.

The copy step replaces the sample certificate in your local app with the one for your server. Keep that change local. Never commit the server key. The server listens on port 8443 on all network interfaces, so use a trusted development network and test data.

### 2. Run the app

1. Open the `SIE-2026` folder in Android Studio and let Gradle sync.
2. Select the emulator and click **Run**.
3. Keep the default server address, `https://10.0.2.2:8443`.
4. Enter a name, email, and password. Tap **Creează cont** to create an account. Use **Logare** to sign in later.

To try delegation, create a second account on another emulator and assign it a task.

### Using a phone

Connect the phone and computer to the same Wi-Fi network. During setup, use the computer's local IPv4 address instead of `10.0.2.2` in both the certificate command and the app URL. If you already generated certificates, move the old `server/tls/` folder aside before creating new ones. Copy the new `ca.crt` and rebuild the app.

[Back to all hackathon projects](../README.md)
