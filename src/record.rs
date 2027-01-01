//! A record of what the engine did, in a SQLite database: every line it logs, one row each.
//!
//! Recording is a side job and must never cost a trade. The trading thread only offers a row to a bounded
//! queue and moves on; a thread of its own does the writing. A row is dropped, and counted, when the queue is
//! full, when the disk has less than `min_free_mb` left, or when the database cannot be opened or written.
//! After a failure the writer tries again every 30 s. Nothing here returns an error to the engine.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use rusqlite::{params, Connection};

use crate::config::Record;

/// Rows waiting to be written; more than this and new ones are dropped.
const QUEUE: usize = 65_536;
/// Rows are gathered for this long, then written in one transaction.
const GATHER: Duration = Duration::from_millis(250);
const RETRY: Duration = Duration::from_secs(30);
const SPACE_CHECK: Duration = Duration::from_secs(5);

const SCHEMA: &str = "
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    CREATE TABLE IF NOT EXISTS events (
        id      INTEGER PRIMARY KEY,
        at_us   INTEGER NOT NULL,   -- when the engine logged it, µs since the epoch
        run     TEXT NOT NULL,      -- one start of the service; also the middle of its client order IDs
        event   TEXT NOT NULL,      -- start, create, created, cancel, fill, flatten, status, HALTED, ...
        market  TEXT,
        cid     TEXT,               -- client order ID, where the event is about one order
        data    TEXT NOT NULL       -- the whole line as logged, JSON
    );
    CREATE INDEX IF NOT EXISTS events_event ON events (event, at_us);
    CREATE INDEX IF NOT EXISTS events_cid ON events (cid) WHERE cid IS NOT NULL;
";

pub struct Row {
    pub at_us: i64,
    pub event: String,
    pub market: Option<String>,
    pub cid: Option<String>,
    pub data: String,
}

enum Item {
    Row(Row),
    /// Write what is queued, then answer.
    Flush(SyncSender<()>),
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum State {
    Ok = 0,
    /// Less than `min_free_mb` free: nothing is written until there is room again.
    DiskLow = 1,
    /// The database could not be opened or written; tried again every 30 s.
    Failed = 2,
}

struct Recorder {
    tx: SyncSender<Item>,
}

static RECORDER: OnceLock<Recorder> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static STATE: AtomicU8 = AtomicU8::new(State::Ok as u8);

/// Starts the writer. Call once, before the first `push`. Never fails: at worst nothing is recorded.
pub fn start(cfg: &Record, run: &str) {
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    let writer = Writer { path: cfg.db.clone(), min_free: cfg.min_free_mb.saturating_mul(1 << 20), run: run.to_string(), db: None, retry_at: None, space: None };
    match std::thread::Builder::new().name("record".into()).spawn(move || writer.run(rx)) {
        Ok(_) => {
            let _ = RECORDER.set(Recorder { tx });
        }
        Err(e) => eprintln!("record: not recording, the writer thread did not start: {e}"),
    }
}

/// Offers a row to the writer. Returns at once whatever happens to it.
pub fn push(row: Row) {
    let Some(r) = RECORDER.get() else { return };
    if r.tx.try_send(Item::Row(row)).is_err() {
        DROPPED.fetch_add(1, Relaxed);
    }
}

/// Rows written, rows dropped and the writer's state, for the status line. None when not recording.
pub fn stats() -> Option<(u64, u64, &'static str)> {
    RECORDER.get()?;
    let state = match STATE.load(Relaxed) {
        0 => "ok",
        1 => "disk low",
        _ => "failed",
    };
    Some((WRITTEN.load(Relaxed), DROPPED.load(Relaxed), state))
}

/// Waits, at most `wait`, for what is queued to be written. For the end of the service.
pub fn flush(wait: Duration) {
    let Some(r) = RECORDER.get() else { return };
    let (tx, rx) = mpsc::sync_channel(1);
    match r.tx.try_send(Item::Flush(tx)) {
        Ok(()) => {
            let _ = rx.recv_timeout(wait);
        }
        Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {}
    }
}

struct Writer {
    path: PathBuf,
    min_free: u64,
    run: String,
    db: Option<Connection>,
    retry_at: Option<Instant>,
    /// When free space was last looked at, and whether there was enough.
    space: Option<(Instant, bool)>,
}

impl Writer {
    fn run(mut self, rx: Receiver<Item>) {
        let mut rows = Vec::new();
        loop {
            let mut waiting = Vec::new();
            let mut closed = false;
            match rx.recv() {
                Ok(Item::Row(r)) => rows.push(r),
                Ok(Item::Flush(done)) => waiting.push(done),
                Err(_) => return,
            }
            let until = Instant::now() + GATHER;
            while waiting.is_empty() && rows.len() < QUEUE {
                match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
                    Ok(Item::Row(r)) => rows.push(r),
                    Ok(Item::Flush(done)) => waiting.push(done),
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }
            // A flush covers everything queued before it.
            if !waiting.is_empty() {
                while let Ok(item) = rx.try_recv() {
                    match item {
                        Item::Row(r) => rows.push(r),
                        Item::Flush(done) => waiting.push(done),
                    }
                }
            }
            if !rows.is_empty() {
                match self.write(&rows) {
                    Ok(()) => {
                        WRITTEN.fetch_add(rows.len() as u64, Relaxed);
                    }
                    Err(why) => {
                        DROPPED.fetch_add(rows.len() as u64, Relaxed);
                        if let Some(why) = why {
                            eprintln!("record: {} rows dropped, trying again in {} s: {why}", rows.len(), RETRY.as_secs());
                        }
                    }
                }
                rows.clear();
            }
            for done in waiting {
                let _ = done.try_send(());
            }
            if closed {
                return;
            }
        }
    }

    /// Writes the rows in one transaction. The error is None when the reason was already reported.
    fn write(&mut self, rows: &[Row]) -> Result<(), Option<String>> {
        if !self.has_space() {
            return Err(None);
        }
        if self.retry_at.is_some_and(|t| Instant::now() < t) {
            return Err(None);
        }
        self.retry_at = None;
        let result = self.insert(rows);
        match &result {
            Ok(()) => self.set(State::Ok),
            Err(_) => {
                // Start again from a fresh connection next time.
                self.db = None;
                self.retry_at = Some(Instant::now() + RETRY);
                self.set(State::Failed);
            }
        }
        result.map_err(|e| Some(e.to_string()))
    }

    fn insert(&mut self, rows: &[Row]) -> rusqlite::Result<()> {
        if self.db.is_none() {
            if let Some(dir) = self.path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let db = Connection::open(&self.path)?;
            db.busy_timeout(Duration::from_secs(2))?;
            db.execute_batch(SCHEMA)?;
            self.db = Some(db);
        }
        let run = self.run.as_str();
        let tx = self.db.as_mut().unwrap().transaction()?;
        {
            let mut insert = tx.prepare_cached("INSERT INTO events (at_us, run, event, market, cid, data) VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
            for r in rows {
                insert.execute(params![r.at_us, run, r.event, r.market, r.cid, r.data])?;
            }
        }
        tx.commit()
    }

    fn has_space(&mut self) -> bool {
        if let Some((at, ok)) = self.space {
            if at.elapsed() < SPACE_CHECK {
                return ok;
            }
        }
        // If the free space cannot be read, SQLite's own "disk full" error is the backstop.
        let free = free_bytes(self.path.parent().unwrap_or(Path::new(".")));
        let ok = free.is_none_or(|f| f >= self.min_free);
        if !ok {
            if STATE.load(Relaxed) != State::DiskLow as u8 {
                eprintln!("record: {} MB free, under the {} MB to keep: not recording until there is room", free.unwrap_or(0) >> 20, self.min_free >> 20);
            }
            self.set(State::DiskLow);
        } else if STATE.load(Relaxed) == State::DiskLow as u8 {
            eprintln!("record: there is room again, recording");
            self.set(State::Ok);
        }
        self.space = Some((Instant::now(), ok));
        ok
    }

    fn set(&self, s: State) {
        STATE.store(s as u8, Relaxed);
    }
}

/// Bytes an unprivileged process can still write on the filesystem holding `dir`.
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut s = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is a NUL-terminated string and `s` is room for one statvfs, filled in on success.
    let s = unsafe {
        if libc::statvfs(path.as_ptr(), s.as_mut_ptr()) != 0 {
            return None;
        }
        s.assume_init()
    };
    Some(s.f_bavail as u64 * s.f_frsize as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(event: &str, cid: Option<&str>) -> Row {
        Row { at_us: 1, event: event.into(), market: Some("M".into()), cid: cid.map(Into::into), data: "{}".into() }
    }

    fn writer(path: PathBuf, min_free: u64) -> Writer {
        Writer { path, min_free, run: "r".into(), db: None, retry_at: None, space: None }
    }

    #[test]
    fn writes_and_survives_failures() {
        let dir = std::env::temp_dir().join(format!("chud-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // Written, and read back.
        let mut w = writer(dir.join("a/engine.db"), 0);
        w.write(&[row("create", Some("ce-1")), row("status", None)]).unwrap();
        let n: i64 = w.db.as_ref().unwrap().query_row("SELECT count(*) FROM events WHERE run = 'r' AND cid = 'ce-1'", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 1);

        // A path that cannot be a database: an error once, then quiet until the retry is due.
        std::fs::write(dir.join("file"), b"x").unwrap();
        let mut bad = writer(dir.join("file/engine.db"), 0);
        assert!(matches!(bad.write(&[row("create", None)]), Err(Some(_))));
        assert!(matches!(bad.write(&[row("create", None)]), Err(None)));
        // It recovers once the path works.
        bad.path = dir.join("b.db");
        bad.retry_at = Some(Instant::now());
        bad.write(&[row("create", None)]).unwrap();

        // Too little room: nothing is written, not even the file.
        let mut full = writer(dir.join("c.db"), u64::MAX);
        assert!(matches!(full.write(&[row("create", None)]), Err(None)));
        assert!(!dir.join("c.db").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
