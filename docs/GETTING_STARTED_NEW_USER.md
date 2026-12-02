# Jarvis: getting started

Jarvis is a voice assistant for Windows: say "Hey Jarvis" and ask it to open apps, set timers, look things up, and more.

## You need

- A Windows 10 or 11 PC with a microphone and an internet connection.
- The **download link**, a **username** and a **password** from the person who gave you Jarvis.
- About 1 GB of free disk space.

## Install (once, about 5 minutes)

1. **Download** the Jarvis zip from the link you were given.
2. **Extract it:** right-click the zip, choose **Extract All...**, pick a folder (Documents is fine) and click **Extract**.
   Don't run Jarvis from inside the zip; it needs the whole folder.
3. Open the extracted **Jarvis** folder and double-click **Jarvis.exe**.
   - If Windows says **"Windows protected your PC"**, click **More info**, then **Run anyway**.
     Windows shows this for apps that aren't signed with a paid certificate.
4. **Sign in:** type the username, press Enter, then the password (it stays hidden as you type), and press Enter.
   The first sign-in can take up to a minute while the server wakes up.
5. **Add your AI key** when Jarvis asks for one. It's free and it's yours (nobody else's key is shared):
   1. Open <https://console.groq.com/keys> and sign in (or sign up; it's free, no card needed).
   2. Click **Create API Key**, give it any name and create it.
   3. Copy the key right away (Groq shows it only once). It starts with `gsk_`.
   4. Back in the Jarvis window, paste with **right-click** or **Ctrl+V** and press **Enter**.
      The key stays hidden while you paste, which is normal.

   Jarvis checks the key and says **"Saved your Groq key ending in ...xxxx"**.
6. Jarvis loads its speech models (a few seconds). Then say **"Hey Jarvis"**, wait for the beep, and say what you want.

From then on, double-click **Jarvis.exe** and it starts straight away. You don't sign in or paste the key again.

## Things to say

| Say | What happens |
|---|---|
| "Hey Jarvis, open Chrome" | Opens the app |
| "Hey Jarvis, what's the weather today?" | Looks it up and tells you |
| "Hey Jarvis, set a timer for 10 minutes" | Tells you when the time is up |
| "Hey Jarvis, remind me to call mom at 6" | Reminds you at 6 |
| "Hey Jarvis, what's on my screen?" | Looks at the window you're using and tells you (needs a free Gemini key, see below) |
| "Hey Jarvis, new tab" / "close this tab" / "read this page" | Works your browser |
| "Hey Jarvis, take a screenshot" / "turn on dark mode" | Saves it in Pictures\Screenshots / switches the theme |
| "Hey Jarvis, write a leave letter and save it as a Word document" | Writes it and opens it |
| "Hey Jarvis, create a routine called work mode: open Chrome and set the volume to 30" | Then just say "work mode" |
| "Hey Jarvis, convert 100 dollars to rupees" / "what time is it in London?" | Today's rate / the time there |
| "Hey Jarvis" or "stop" while Jarvis is talking | Stops talking ("Hey Jarvis" then listens for your next request) |
| "OK Jarvis, go to sleep" | Stops listening until the next "Hey Jarvis" |
| "Jarvis, goodbye" | Closes Jarvis (plain "Goodbye" only works right after Jarvis has spoken) |

Press **Ctrl+Alt+J** at any time to stop whatever Jarvis is doing.
Before deleting, sending or other risky actions, Jarvis asks you first.

## Other shortcuts in the Jarvis folder

| File | What it does |
|---|---|
| **Type instead of talk.bat** | Type your requests instead of speaking (no microphone needed) |
| **Change API key.bat** | Paste a different AI key |
| **Connect phone (Telegram).bat** | Use Jarvis from your phone: make a bot with @BotFather in Telegram, paste its token here, then send your bot the code it shows. Only your Telegram account can use it |
| **Add another AI key.bat** | Add a free Cerebras, Gemini or OpenRouter key. Each free service allows only so much a minute; with two, Jarvis switches to the other when one is busy instead of waiting |
| **Sign out of this PC.bat** | Signs this PC out of your account |
| **Check setup.bat** | Checks the AI key, the sign-in, the microphone and the voice |

## If something goes wrong

| Jarvis says or does | What to do |
|---|---|
| "Wrong username or password." | Check them with the person who gave you Jarvis. After several wrong tries you have to wait 15 minutes. |
| "This account has been disabled by the administrator." or "...has expired." | Ask the person who gave you Jarvis. |
| "This account is already signed in on as many devices as it is allowed." | Run **Sign out of this PC.bat** on your other PC, or ask for more devices. |
| "can't reach the license server" | Check your internet connection and try again in a minute (the server may be waking up). If only the license server is down, Jarvis keeps working for 12 hours after it last checked in. |
| "Groq didn't accept that key." | Copy the whole key again. If it still fails, create a new key on the Groq page. |
| Doesn't react to "Hey Jarvis" | Run **Check setup.bat**. In Windows Settings → Privacy & security → Microphone, allow **desktop apps** to use the microphone. Say "Hey Jarvis" clearly and a bit louder. |
| Says it's busy or rate-limited | Groq's free plan allows a limited number of requests per minute. Wait a minute. |
| Your antivirus blocks or deletes Jarvis.exe | Some antivirus programs distrust new, unsigned apps. Restore it from quarantine or allow it, if you trust where it came from. |

## Your privacy

- Your sign-in and your API key are kept only on this PC, for your Windows account (in `%LOCALAPPDATA%\Jarvis`), encrypted by Windows.
- Your API key is only ever sent to Groq. The license server only sees your username, your PC's name and the Jarvis version, never what you say.
- What you say to Jarvis is sent to Groq (speech recognition and answers), and Jarvis's replies go to
  Microsoft's online voice service to be spoken. Web searches and weather go to those websites.
  Jarvis listens for "Hey Jarvis" on your PC itself. Audio goes to Groq only after that, while
  Jarvis is awake, or as a short clip when it isn't sure it heard "Hey Jarvis".
- Only when you ask what's on your screen, a picture of that window goes to Google's free Gemini
  service (or OpenRouter). Password managers and sign-in windows are never photographed. To use this,
  get a free key at https://aistudio.google.com/apikey and add a line `GEMINI_API_KEY=your-key` to
  the file `.env` in `%LOCALAPPDATA%\Jarvis` (create it if it isn't there), then restart Jarvis.

## Updating

When you get a new version, delete the old Jarvis folder and extract the new zip in its place.
Your sign-in, key and settings are kept, so it starts straight away.
