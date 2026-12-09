// The call's microphone outlives individual turns. Each open gets a new serial so frames from a
// closing capture cannot enter the next one. Wire offsets count whole samples, never wall time.
use super::{CALL_EXIT_GRACE, CAPTURE_READ, Event, MIC_RATE, Process, SAMPLE_BYTES, VOICE_LEAD, shell};
use std::{collections::VecDeque, process::Stdio};
use tokio::{io::AsyncReadExt, sync::{mpsc, oneshot}, task::JoinHandle, time::Instant};

#[derive(Default)]
pub(super) struct Microphone {
    capture: Option<(Option<oneshot::Sender<()>>, JoinHandle<()>)>,
    serial: u64,
    wanted: bool,
    partial: Option<u8>,
    kept: VecDeque<u8>,
    pub(super) samples: u64,
    pub(super) floor: u64,
    pub(super) spawned_at: i64,
    // A newly chosen hear program starts counting from its first mic frame, at this offset.
    pub(super) hear_base: u64,
    pub(super) opened: bool,
}

impl Microphone {
    pub(super) fn current(&self, serial: u64) -> bool { self.capture.is_some() && self.serial == serial }

    pub(super) fn is_open(&self) -> bool { self.capture.is_some() }

    // A finite capture (a recorded clip) stays ended until the next open or explicit press.
    pub(super) fn update(&mut self, wanted: bool, press: bool, command: &str, events: &mpsc::UnboundedSender<Event>) -> Result<(), String> {
        let start = wanted && (press || !self.wanted) && !self.is_open();
        self.wanted = wanted;
        if !wanted { self.stop(); }
        if !start { return Ok(()); }
        let process = Process::spawn(shell(command).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(super::log_output())).map_err(|error| format!("voice.capture: {error}"))?;
        self.serial += 1;
        self.spawned_at = crate::clock::now_ms();
        self.floor = self.samples;
        self.opened = true;
        self.partial = None;
        self.kept.clear();
        let (stop, stopped) = oneshot::channel();
        self.capture = Some((Some(stop), tokio::spawn(capture(process, self.serial, events.clone(), stopped))));
        Ok(())
    }

    // Close the device but let the program flush. An explicit press can instead abort it and open
    // a new capture. Return true if there will be an EOF event for the flushed frames.
    pub(super) fn stop(&mut self) -> bool {
        let Some((stop, _)) = &mut self.capture else { return false };
        if let Some(stop) = stop.take() { let _ = stop.send(()); }
        true
    }

    pub(super) fn finished(&mut self) {
        if self.capture.take().is_some_and(|(stop, _)| stop.is_none()) { self.wanted = false; }
    }

    pub(super) fn abort(&mut self) {
        if let Some((_, task)) = self.capture.take() { task.abort(); }
        self.wanted = false;
    }

    // Capture reads can split a sample. Keep only the last maxSeconds of whole samples and return
    // the same normalized frame to both jobs, so their offsets and the copy to replay agree.
    pub(super) fn frame(&mut self, mut pcm: Vec<u8>, max_seconds: u64) -> Vec<u8> {
        if let Some(byte) = self.partial.take() { pcm.insert(0, byte); }
        if !pcm.len().is_multiple_of(SAMPLE_BYTES) { self.partial = pcm.pop(); }
        self.samples += (pcm.len() / SAMPLE_BYTES) as u64;
        self.kept.extend(&pcm);
        let limit = max_seconds.saturating_mul(MIC_RATE * SAMPLE_BYTES as u64);
        let excess = (self.kept.len() as u64).saturating_sub(limit);
        self.kept.drain(..excess as usize);
        pcm
    }

    // Kept audio starts just before the first word, but never replays across a mic gap or past the
    // ring's ceiling. The next live frame starts immediately after this copy.
    pub(super) fn before_word(&self, from: u64) -> Vec<u8> {
        let lead = (VOICE_LEAD.as_millis() as u64 * MIC_RATE) / 1_000;
        let first = self.samples - (self.kept.len() / SAMPLE_BYTES) as u64;
        let skip = (from.saturating_sub(lead).max(first).min(self.samples) - first) as usize * SAMPLE_BYTES;
        self.kept.iter().skip(skip).copied().collect()
    }
}

// Capture writes frames until EOF or closure. Give it time to flush after SIGTERM; aborting this
// task on hangup instead kills the process group at once.
async fn capture(mut process: Process, serial: u64, events: mpsc::UnboundedSender<Event>, mut stopped: oneshot::Receiver<()>) {
    if let Some(mut output) = process.child.stdout.take() {
        let mut buffer = vec![0; CAPTURE_READ];
        let mut grace = None;
        loop {
            tokio::select! {
                read = output.read(&mut buffer) => match read {
                    Ok(0) | Err(_) => break,
                    Ok(read) => { if events.send(Event::Mic(serial, buffer[..read].to_vec())).is_err() { return; } }
                },
                _ = &mut stopped, if grace.is_none() => { process.signal(libc::SIGTERM); grace = Some(Instant::now() + CALL_EXIT_GRACE); }
                () = tokio::time::sleep_until(grace.unwrap_or_else(Instant::now)), if grace.is_some() => break,
            }
        }
    }
    process.stop(std::time::Duration::ZERO).await;
    let _ = events.send(Event::MicEnded(serial));
}
