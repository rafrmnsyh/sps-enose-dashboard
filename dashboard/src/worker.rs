use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use crate::{Params, RunResult, find_root, execute_pipeline};

pub struct BackgroundWorker {
    tx: Sender<Params>,
    rx: Receiver<Result<RunResult, String>>,
    pub is_busy: bool,
}

impl BackgroundWorker {
    pub fn new() -> Self {
        let (req_tx, req_rx) = mpsc::channel::<Params>();
        let (res_tx, res_rx) = mpsc::channel::<Result<RunResult, String>>();

        thread::spawn(move || {
            let root = find_root();
            while let Ok(params) = req_rx.recv() {
                let res = execute_pipeline(&root, &params);
                let _ = res_tx.send(res);
            }
        });

        Self {
            tx: req_tx,
            rx: res_rx,
            is_busy: false,
        }
    }

    pub fn request(&mut self, params: Params) {
        self.is_busy = true;
        let _ = self.tx.send(params);
    }

    pub fn poll(&mut self) -> Option<Result<RunResult, String>> {
        if let Ok(res) = self.rx.try_recv() {
            self.is_busy = false;
            Some(res)
        } else {
            None
        }
    }
}
