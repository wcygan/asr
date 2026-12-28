// The Blood host calls these functions on one thread. No borrowed buffers
// survive an FFI call. One worker owns each Metal context for its lifetime.
use crate::engine::CohereMetalEngine;
use anyhow::{Context, Result, ensure};
use std::{
    cell::RefCell,
    io::Read,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex, mpsc::*},
    thread,
};

struct Job {
    pcm: Vec<f32>,
    reply: Sender<Result<String>>,
}
enum Output {
    Ready(String),
    Worker(Receiver<Result<String>>),
}

#[derive(Default)]
struct Session {
    child: Option<Child>,
    batch: Option<CohereMetalEngine>,
    tx: Option<Sender<Job>>,
    threads: Vec<thread::JoinHandle<()>>,
    pending: std::collections::VecDeque<Output>,
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.tx.take();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
thread_local! {static STATE:RefCell<Session>=RefCell::default();}
fn call(f: impl FnOnce(&mut Session) -> Result<i64>) -> i64 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| STATE.with_borrow_mut(f))) {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            eprintln!("asr: {e:#}");
            -1
        }
        Err(_) => -1,
    }
}
fn worker(rx: Arc<Mutex<Receiver<Job>>>, dir: PathBuf, ready: Sender<Result<()>>) {
    let mut engine = match CohereMetalEngine::open(&dir, 1) {
        Ok(m) => m,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    drop(ready);
    loop {
        let next = rx.lock().unwrap().recv();
        let Ok(job) = next else { break };
        let result = engine.transcribe(&job.pcm);
        let _ = job.reply.send(result);
    }
}
#[unsafe(no_mangle)]
extern "C" fn asr_start(n: u64, width: u64) -> i64 {
    call(|s| {
        const REVISION: &str = "48365bd792a8542f8a833ee468c261106a9dc80d";
        let dir = std::env::var_os("ASR_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                    .join("Library/Application Support/Nemo/models")
                    .join(REVISION)
            });
        if width > 0 {
            s.batch = Some(CohereMetalEngine::open(&dir, width as usize)?);
            return Ok(0);
        }
        let (tx, rx) = channel();
        let rx = Arc::new(Mutex::new(rx));
        s.tx = Some(tx);
        for _ in 0..n {
            let (signal, ready) = channel();
            let (r, d) = (rx.clone(), dir.clone());
            s.threads.push(thread::spawn(move || worker(r, d, signal)));
            ready.recv()??;
        }
        Ok(0)
    })
}
#[unsafe(no_mangle)]
extern "C" fn asr_close() {
    STATE.with_borrow_mut(|s| *s = Session::default());
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_open(p: *const u8, n: usize) -> i64 {
    call(|s| {
        let path = std::str::from_utf8(unsafe { std::slice::from_raw_parts(p, n) })?;
        let file = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
        ensure!(file.is_file(), "expected a local file");
        s.child = Some(
            Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                ])
                .arg(file)
                .args([
                    "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "-",
                ])
                .stdout(Stdio::piped())
                .spawn()
                .context("run ffmpeg")?,
        );
        Ok(0)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_fill(p: *mut i16, n: usize) -> i64 {
    call(|s| {
        let Some(child) = s.child.as_mut() else {
            return Ok(0);
        };
        let buf = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), n * 2) };
        let mut used = 0;
        while used < buf.len() {
            let k = child.stdout.as_mut().unwrap().read(&mut buf[used..])?;
            if k == 0 {
                ensure!(child.wait()?.success(), "audio decode failed");
                s.child = None;
                break;
            }
            used += k;
        }
        ensure!(used % 2 == 0, "truncated PCM");
        Ok((used / 2) as i64)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_push(p: *const i16, n: usize) -> i64 {
    call(|s| {
        ensure!((1..=512000).contains(&n), "invalid audio segment");
        let pcm = unsafe { std::slice::from_raw_parts(p, n) }
            .iter()
            .map(|&x| x as f32 / 32768.)
            .collect();
        let (reply, r) = channel();
        s.tx.as_ref()
            .unwrap()
            .send(Job { pcm, reply })
            .map_err(|_| anyhow::anyhow!("worker exited"))?;
        s.pending.push_back(Output::Worker(r));
        Ok(0)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_pop(p: *mut u8, n: usize) -> i64 {
    call(|s| {
        let text = match s.pending.pop_front().context("no outstanding segment")? {
            Output::Ready(text) => text,
            Output::Worker(rx) => rx.recv()??,
        };
        ensure!(text.len() <= n, "transcript overflow");
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), p, text.len()) };
        Ok(text.len() as i64)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_prepare(p: *const i16, n: usize, slot: u64) -> i64 {
    call(|s| {
        let pcm: Vec<_> = unsafe { std::slice::from_raw_parts(p, n) }
            .iter()
            .map(|&x| x as f32 / 32768.)
            .collect();
        let frames = s.batch.as_mut().unwrap().prepare(&pcm, slot as usize)?;
        Ok(i64::from(frames))
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_advance(
    p: *const u32,
    n: usize,
    depth: u64,
    steps: u64,
    matrix: u64,
    out: *mut u32,
    len: usize,
) -> i64 {
    call(|s| {
        s.batch.as_mut().unwrap().advance(
            unsafe { std::slice::from_raw_parts(p, n) },
            depth as usize,
            steps as usize,
            matrix != 0,
            unsafe { std::slice::from_raw_parts_mut(out, len) },
        )?;
        Ok(0)
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn asr_finish(p: *const u32, n: usize) -> i64 {
    call(|s| {
        let ids = if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p, n) }
        };
        let text = s.batch.as_ref().unwrap().tokenizer.decode(ids);
        s.pending.push_back(Output::Ready(text));
        Ok(0)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn asr_prompts(p: *mut u32, n: usize) -> i64 {
    call(|s| {
        s.batch
            .as_mut()
            .unwrap()
            .prompts(unsafe { std::slice::from_raw_parts_mut(p, n) })?;
        Ok(0)
    })
}
