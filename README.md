# J.A.R.V.I.S. — Python CLI & Voice AI Assistant

A modular Python terminal assistant powered by the **Google Gemini Interactions API** (`google-genai`, defaulting to `gemini-helium`) with an intelligent **built-in offline fallback**, persistent SQLite memory, safe automation tools, and optional voice I/O.

## Features

- **Gemini AI Chat + Automatic Tool Calling**: Uses the official `google-genai` Interactions API (`client.interactions.create`) with stateful multi-turn context (`previous_interaction_id`) and automatic function-calling loops.
- **Built-in Local Fallback Mode**: Works immediately with zero API keys or network connectivity — automatically handles time, math, system diagnostics, notes, tasks, timers, and workspace file inspection offline, and gracefully falls back if the Gemini API is unavailable.
- **Persistent SQLite Memory**: Stores notes, prioritized tasks, and conversation history locally in `~/.jarvis/jarvis.db` (configurable via `--data-dir` or `JARVIS_DATA_DIR`).
- **Safe Local Automation Tools**:
  - AST-sandboxed scientific calculator (`25 * 48 + sqrt(144)`, `15% of 240`, trig, factorials — no `eval()`).
  - System diagnostics (OS, CPU count, load average, memory, disk usage).
  - Workspace-scoped file listing, searching, and snippet reading (prevents path traversal).
  - Non-blocking background countdown timers.
- **Optional Voice I/O**: Supports Text-to-Speech (`pyttsx3`, `say`, `espeak-ng`, `espeak`) and microphone Speech-to-Text (`SpeechRecognition`), while degrading cleanly on headless Linux terminals.
- **Interactive HUD & One-Shot Automation**: Launch an interactive Rich terminal session (`jarvis`) or script single commands (`jarvis "calculate 15% of 240" --json`).

## Project Structure

```text
JARVIS/
├── pyproject.toml
├── .env.example
├── README.md
├── src/jarvis/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py     # Environment & runtime configuration
│   ├── memory.py     # SQLite persistence for notes, tasks, history
│   ├── tools.py      # Automation tools & Gemini function declarations
│   ├── brain.py      # Ordered Gemini model fallback (gemini-helium -> gemini-3.5-flash-lite -> local fallback)
│   ├── ai.py         # JarvisAssistant coordinator & LocalFallbackEngine
│   ├── voice.py      # Optional TTS / STT adapter
│   └── cli.py        # Rich terminal HUD & CLI entrypoint
└── tests/
    └── test_jarvis.py
```

## Quick Start

```bash
cd /home/antigravity/JARVIS
source .venv/bin/activate

# Launch interactive mode (works immediately in Local Fallback Mode)
jarvis

# Run one-shot commands
jarvis "system status"
jarvis "calculate 25 * 48 + sqrt(144)"
jarvis "add task [high] Deploy release v1"
jarvis "list tasks" --json
```

### Enable Gemini AI Mode

Copy `.env.example` to `.env` and add your Gemini API key (or export it in your shell):

```bash
export GEMINI_API_KEY="your-api-key"
jarvis
```

You can also switch models on the fly with `--model gemini-4-neon` or `/model gemini-4-carbon` inside the REPL.

### Brain Standalone & Commands (`brain.py`)

`src/jarvis/brain.py` also works as a simple self-contained module (`python -m jarvis.brain`):

- **Ordered Fallback + Router**: Classifies questions as `easy` (`gemini-helium` -> `gemini-3.5-flash-lite` -> `local-fallback`) or `hard` (`gemini-4-neon` -> `gemini-helium` -> `gemini-3.5-flash-lite` -> `local-fallback`), waiting `1` second between retries and printing the chosen route and answering model.
- **SQLite Memory**: Stores `(time, question, answer)` in `src/jarvis/jarvis_memory.db`, injects the last 6 exchanges (each cut to 1000 chars) as context, and supports `history` and `forget`.
- **Web Search**: `search <topic>` fetches the top 5 DuckDuckGo results via `duckduckgo-search` and answers using only those results.
- **Phone Alerts**: `notify <text>` posts to `https://ntfy.sh/$NTFY_TOPIC` using `requests` (set `export NTFY_TOPIC="your-topic"`).

### Optional Voice Support

```bash
pip install -e ".[voice]"
jarvis --voice
```

## Running Tests

```bash
pytest -v
```

## Security Note on Self-Repair

JARVIS's self-repair AST check and isolated subprocess execution are **defense-in-depth only — they are NOT a real security sandbox** (there is no OS container, VM, filesystem namespace, or kernel network sandbox).

`SELF_REPAIR_ENABLED` defaults to `False`, and **self-repair should stay OFF unless you are actively watching**. Even when enabled, applying any proposed fix requires two separate manual confirmations (first `yes` to run isolated verification and inspect the full final diff and SHA-256 hash, then the exact word `APPLY`), followed by an automatic post-apply `protected_tests` run with automatic rollback if anything fails.

## Offline Backup System (`backup_system/backup.py`)

`backup_system/backup.py` is a **standalone, standard-library-only, offline** backup tool. `src/jarvis/brain.py` never imports it, it makes zero network requests, and it requires **no API keys and no Google OAuth tokens**. Google Drive for Desktop handles syncing the destination folder after each finished, checked snapshot is written.

### Important Limitations & Rules (Read First)

- **Not truly protected from same-user code (Windows/OS privilege limit):** `backup_system/` and `protected_tests/` are **NOT truly protected from code running as your same Windows user account**. Any Python script or compromised process executing under your OS user has filesystem permission to modify or delete those folders. The path write guards in `brain.py` and the external hash baseline in `protected_tests/backup_system_baseline.json` are **defense-in-depth and tamper-detection only**, not an OS security boundary.
- **Never put the live database inside Google Drive / `JARVIS_BACKUP_DIR`:** Keep your live SQLite database strictly outside your Google Drive sync folder (for example in your local JARVIS project directory). Syncing a live SQLite database directly with cloud sync software risks file-lock conflicts and corruption. Only finished, integrity-checked snapshots are written to `JARVIS_BACKUP_DIR`, and `backup.py` refuses to run if the live DB overlaps `JARVIS_BACKUP_DIR`.
- **Not a full machine backup:** Code snapshots copy only an explicit allowlist of JARVIS source files (excluding `.env`, secrets, keys, tokens, credentials, `.venv/`, caches, `backups/`, `reports/`, `*.db`, and `*.log`). **This is NOT a full machine backup** — back up your OS, documents, and `.env`/keys separately using a dedicated backup solution.
- **Hashes prove consistency, NOT authenticity:** SHA-256 hashes in manifests verify that a backup file has not drifted or corrupted relative to its manifest. **A matching hash proves consistency with the manifest, not cryptographic authenticity** — anyone who can rewrite both the snapshot and the manifest can produce matching hashes. File presence alone never guarantees your backups are safe.
- **No automatic deletion:** Automatic backup pruning in `brain.py` is permanently turned OFF (`AUTO_PRUNE_BACKUPS = False`), and `backup_system/backup.py` never overwrites a dated snapshot or deletes any backup automatically.

### Destination Layout (`JARVIS_BACKUP_DIR`)

Set the environment variable `JARVIS_BACKUP_DIR` to a dedicated folder outside the JARVIS project (for example `G:\My Drive\JARVIS_Backups` or `C:\Users\<You>\Google Drive\JARVIS_Backups`):

```text
%JARVIS_BACKUP_DIR%/
├── database/        # Integrity-checked SQLite online backup snapshots (UTC timestamped)
├── code/            # Allowlisted source code snapshots in dated folders (UTC timestamped)
├── permanent/       # Redacted text exports of 'permanent' exchanges (allowlisted fields only)
├── temporary/       # Redacted text exports of 'temporary' exchanges (allowlisted fields only)
├── deleted_30_days/ # Verified quarantine archives (+ .sha256) kept restorable >= 30 days
├── manifests/       # JSON manifests + companion .sha256 files (no secrets)
└── logs/            # Redacted JSON-lines run log (backup.log) + cross-process lock file
```

### Memory Classification, Manual Deletion, Quarantine & Restore

- **Memory types (`memory_type`):** Every exchange in `memory` is classified strictly as `'temporary'` (default) or `'permanent'`.
  - `keep <id>` / `unkeep <id>`: Marks ONE exact exchange ID (`history` shows `[id=<id>] [<memory_type>]`), prints a short redacted preview, and requires typing `yes`. Ambiguous or missing targets make zero changes. Never marks a whole conversation permanent unless you explicitly run `keep conversation` and type `yes`.
- **Protected `forget` & `summarize`:** Neither `forget`, `forget all`, nor `summarize` can ever remove `'permanent'` rows. Any removal of `'temporary'` rows requires typing `yes` and writes a verified quarantine copy under `deleted_30_days/` and `memory_quarantine` first.
- **Manual `cleanup` & 30-day quarantine:**
  - `cleanup`: Read-only dry-run listing temporary exchanges older than 7 days and quarantined items >= 30 days old (changes nothing).
  - `cleanup delete <id>`: Temporary exchanges require typing `yes`; **permanent exchanges require two separate confirmations: `yes`, then the exact word `DELETE`**. Missing, unclear, interrupted, or timed-out confirmation takes no action. Before deleting an active row, JARVIS creates and verifies a quarantine archive under `deleted_30_days/` and `memory_quarantine` inside a transaction; if verification fails, the active row is left untouched.
  - `cleanup purge <quarantine_id>`: Allowed only after 30 days in quarantine, requiring fresh manual approval with the same confirmation rules.
  - **No forensic erasure promise:** Deleting or purging records does **NOT** guarantee forensic erasure from SSD wear-leveling blocks, SQLite journals/WAL, Google Drive version history, or cloud sync caches.
- **Restore (`restore`):** Lists quarantined items, validates archive bytes + `.sha256` + metadata first, refuses to overwrite if `original_id` conflicts with an existing row, restores the original `id`, `memory_type`, and timestamps transactionally, verifies readability, and keeps the quarantine copy intact afterwards.

### Manual Usage, Verification & Retention (`backupcheck` & `retention`)

```bash
# Run one backup snapshot (database + code + redacted permanent/temporary text exports)
python backup_system/backup.py run

# Verify latest manifest, companion .sha256, SQLite integrity, code files, and redacted exports
python backup_system/backup.py backupcheck

# Optionally warn if the latest backup is older than 2 hours
python backup_system/backup.py backupcheck --max-age-hours 2

# Report hourly (24), daily (7), and weekly (4) snapshot counts, missed/duplicate runs, and storage advisory
# (Read-only — NEVER deletes or prunes automatically)
python backup_system/backup.py retention

# Or run the read-only check directly inside JARVIS (never imports backup_system)
python -m jarvis.brain backupcheck
```

**Retention bucket rule:** Snapshots are grouped by UTC timestamp — **Hourly (target 24)** counts the newest snapshot per distinct UTC hour (`YYYY-MM-DDTHH`), **Daily (target 7)** counts the newest snapshot per distinct UTC calendar day (`YYYY-MM-DD`), and **Weekly (target 4)** counts the newest snapshot per distinct ISO UTC week (`YYYY-Www`). Nothing is ever pruned automatically; if storage exceeds the advisory limit or free disk space is low, `retention` lists proposed manual removals and waits for your approval.

### Windows Task Scheduler Setup (Hourly While Laptop Is On)

Never put API keys, tokens, or credentials on the Task Scheduler command line. Store only the destination folder path in a **Windows User Environment Variable**.

1. **Set `JARVIS_BACKUP_DIR` as a Windows User Environment Variable:**
   - Open **Start → Edit environment variables for your account**.
   - Under **User variables**, click **New…**
   - Variable name: `JARVIS_BACKUP_DIR`
   - Variable value: your dedicated Google Drive backup folder (e.g., `G:\My Drive\JARVIS_Backups`), strictly outside your JARVIS project folder.
   - Click **OK** to save.
2. **Create the hourly scheduled task (GUI method):**
   - Open **Task Scheduler** (`taskschd.msc`) → **Create Task…** (not Basic Task).
   - **General tab:**
     - Name: `JARVIS Hourly Backup`
     - Select **Run only when user is logged on** (so your user environment variables and mounted Google Drive folder are available).
     - Leave **Run with highest privileges** unchecked.
   - **Triggers tab → New…:**
     - Begin the task: **At log on** (for your user) — or **On a schedule → Daily**.
     - Check **Repeat task every: `1 hour`** for a duration of **Indefinitely**.
     - Ensure **Enabled** is checked → **OK**.
   - **Actions tab → New…:**
     - Action: **Start a program**
     - Program/script: full path to Python (e.g., `C:\Users\<You>\JARVIS\.venv\Scripts\pythonw.exe` or `python.exe`)
     - Add arguments: `C:\Users\<You>\JARVIS\backup_system\backup.py run`
     - Start in: `C:\Users\<You>\JARVIS`
     - *(No credentials or secrets on the command line.)*
   - **Conditions tab:**
     - **Uncheck** *Start the task only if the computer is on AC power* (if you want backups while running on battery).
     - Leave *Wake the computer to run this task* **unchecked** (so it only runs while the laptop is awake/on).
   - **Settings tab:**
     - Check **Allow task to be run on demand**.
     - Check **Run task as soon as possible after a scheduled start is missed** (so an overdue run catches up once the laptop wakes up).
     - Under **If the task is already running**, select **Do not start a new instance** (in addition to `backup.py`'s own cross-process OS file lock).
3. **Equivalent `schtasks` command (run in Command Prompt / PowerShell, no secrets on CLI):**
   ```cmd
   schtasks /Create /TN "JARVIS Hourly Backup" /SC HOURLY /MO 1 /TR "\"C:\Users\<You>\JARVIS\.venv\Scripts\python.exe\" \"C:\Users\<You>\JARVIS\backup_system\backup.py\" run"
   ```
   *(Then open Task Scheduler to enable "Run task as soon as possible after a scheduled start is missed" and "Do not start a new instance".)*

### What Happens When the Laptop Is Off, Asleep, Offline, or Destination Is Missing

- **Laptop is off or asleep:** The hourly trigger does not fire while powered off or suspended. No partial files are written. If *"Run task as soon as possible after a scheduled start is missed"* is enabled, Windows runs a catch-up backup shortly after wake/login; otherwise the gap is visible in `backupcheck --max-age-hours 2` and `retention` as a missed/stale run.
- **Laptop is awake but offline (no internet):** If `JARVIS_BACKUP_DIR` is a local synced Google Drive folder on disk, `backup.py` still creates and verifies the local snapshot normally (it uses zero network calls), and Google Drive for Desktop uploads it automatically once connectivity returns. If Google Drive is streaming-only and its virtual drive letter is unavailable offline, `backup.py` exits non-zero with a clear `FAILED` error and touches zero existing backups.
- **Destination folder missing, drive unmounted, or low disk space:** `backup.py` refuses unsafe paths and aborts before writing if free space is below the safety threshold (`DEFAULT_MIN_FREE_BYTES`), exiting non-zero and leaving all previously saved backups untouched.
- **Concurrent run overlap:** A non-blocking cross-process OS lock (`logs/.backup.lock`) prevents overlapping runs; a second instance logs `SKIPPED_LOCKED` to `logs/backup.log`, exits with code `2`, and never collides with filenames or overwrites existing backups. `backupcheck` surfaces logged `FAILED` and `SKIPPED_LOCKED` entries honestly.

### Restoring JARVIS on a New Windows Laptop (Tested Procedure)

> **Important Cloud Sync Warning:** **Google Drive sync can copy unwanted changes** (accidental deletions, corrupted files, or malware/ransomware modifications) across every connected device. **Google Drive is NOT an independent offline backup.** Periodically copy verified snapshots to an offline external drive stored disconnected from your laptop.

Follow these steps in exact order — **never overwrite live data before testing in a separate folder**:

1. **Install Python and prepare a clean workspace:**
   - Install Python 3.12+ from python.org (check *Add python.exe to PATH*).
   - Create a fresh folder (for example `C:\Users\<You>\JARVIS_restore_test`).
2. **Recreate settings manually (do NOT back up secrets):**
   - Set Windows User Environment Variables (`GEMINI_API_KEY`, `NVIDIA_API_KEY` if used, `NTFY_TOPIC` if used, and `JARVIS_BACKUP_DIR` pointing to your synced backup folder) using freshly created or password-manager-stored keys. Never copy `.env` into backups.
3. **Validate the backup snapshots BEFORE restoring anything:**
   - Copy the latest verified code snapshot from `%JARVIS_BACKUP_DIR%\code\snapshot_<RUN_ID>\` into `C:\Users\<You>\JARVIS_restore_test\`.
   - From `C:\Users\<You>\JARVIS_restore_test`, create a virtual environment and validate the backup destination:
     ```powershell
     py -3.12 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -e ".[dev]"
     python backup_system\backup.py backupcheck
     python backup_system\backup.py retention
     ```
   - Confirm `backupcheck` reports `PASS` (manifest hash, database hash, SQLite integrity, code file hashes, and export hashes all match).
4. **Restore the database snapshot into a separate test folder first:**
   ```powershell
   mkdir C:\Users\<You>\JARVIS_db_restore_test
   copy "$env:JARVIS_BACKUP_DIR\database\jarvis_memory_<RUN_ID>.db" C:\Users\<You>\JARVIS_db_restore_test\jarvis_memory.db
   ```
5. **Check SQLite integrity and schema on the restored copy:**
   ```powershell
   python -c "import sqlite3; c=sqlite3.connect(r'C:\Users\<You>\JARVIS_db_restore_test\jarvis_memory.db'); print('integrity:', c.execute('PRAGMA integrity_check').fetchall()); print('user_version:', c.execute('PRAGMA user_version').fetchone()); print('tables:', [r[0] for r in c.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")]); print('memory_rows:', c.execute('SELECT memory_type, COUNT(*) FROM memory GROUP BY memory_type').fetchall()); c.close()"
   ```
   - Confirm `integrity: [('ok',)]`, `user_version: (2,)`, expected tables (`memory`, `memory_quarantine`, `deletion_audit`, `repairs`, `debates`, `call_events`, `problem_run_locks`, `jarvis_state`), and expected row counts.
6. **Run the automated tests on the test restore:**
   ```powershell
   python -I protected_tests\core_tests.py src\jarvis\brain.py
   pytest -v
   ```
   - Confirm `CORE_TESTS_PASSED` and all `pytest` tests pass.
7. **Start JARVIS in test mode against the separate test database:**
   ```powershell
   python -c "from pathlib import Path; from jarvis import brain; db=Path(r'C:\Users\<You>\JARVIS_db_restore_test\jarvis_memory.db'); print(brain.format_history(db_path=db)); print(brain.run_backupcheck(announce=False))"
   ```
   - Confirm your history, `permanent`/`temporary` classifications, and `backupcheck` output look right.
8. **Only after every check above passes, promote to your live folder:**
   - Copy the verified code to `C:\Users\<You>\JARVIS\` and copy the verified `jarvis_memory.db` into `C:\Users\<You>\JARVIS\src\jarvis\jarvis_memory.db` (keeping any previous live file backed up first).
   - Re-enable the Windows Task Scheduler hourly job using the steps above.




