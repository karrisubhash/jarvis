# Working on JARVIS

This folder is the public repo github.com/karrisubhash/jarvis. Everything committed is public.

## Privacy rules
- **No real people in code, tests or docs.** Use fictional names. Never paste real WhatsApp, contact or email data into fixtures. If a test needs a sound-alike pair, choose fictional names whose `phonetic()` keys match, like Nogzai/Nagesh or Bharath/Barath.
- **Keep personal settings local.** Contact names in `voice.vocabulary` and `voice.corrections`, and profile links, belong in `data/settings.local.yaml`, which is git-ignored. `load_settings()` layers that file over `app/config/settings.yaml`, which stays generic.
- **Never commit** `.env`, anything in `data/` or `logs/`, `license_server/` (a separate repo), or `NEW_USER_CHECKLIST.md`.
- **The pre-commit check is local.** It lives in `.git/hooks/`, is not in the repo, and blocks private terms (listed in `data/jarvis_secrets/private_terms.txt`), API keys and data files. Fix what it reports. Don't bypass it.

## Commits
- Commit each finished change separately, with a message that says what changed and why. Run the related tests first (`pytest -m "not desktop"`).
- Push to `origin main` when a change is done.
- Never rewrite or backdate history, and never split one change into many commits to raise the count.
