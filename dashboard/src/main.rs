mod gnuplot;
mod worker;

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use worker::BackgroundWorker;

const DATASETS: &[&str] = &[
    "beef",
    "pork",
    "nh3h2",
    "explosives",
    "polymer",
    "staircase",
    "calibration",
    "fruit",
];

const BASELINES: &[&str] = &["difference", "ratio", "relative", "none"];
const FILTERS: &[&str] = &[
    "none",
    "moving_average",
    "gaussian",
    "savgol",
    "hampel",
    "butter_lp",
    "fir_lp",
];
const SPEC_METHODS: &[&str] = &["welch", "periodogram", "stft"];
const WINDOWS: &[&str] = &["hann", "hamming", "blackman", "rect"];

#[derive(Serialize, Deserialize, Clone)]
pub struct Params {
    pub dataset: String,
    pub rec_idx: usize,
    pub rec_limit: usize,
    pub channel_idx: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fs_override: Option<f64>,
    pub baseline: String,
    pub n_base: usize,
    pub filter_type: String,
    pub filter_m: usize,
    pub filter_sigma: f64,
    pub savgol_w: usize,
    pub savgol_p: usize,
    pub hampel_k: usize,
    pub butter_order: usize,
    pub butter_fc: f64,
    pub fir_taps: usize,
    pub fir_fc: f64,
    pub spec_method: String,
    pub window: String,
    pub nperseg: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            dataset: "nh3h2".into(),
            rec_idx: 0,
            rec_limit: 8,
            channel_idx: 0,
            fs_override: None,
            baseline: "difference".into(),
            n_base: 5,
            filter_type: "savgol".into(),
            filter_m: 5,
            filter_sigma: 2.0,
            savgol_w: 11,
            savgol_p: 3,
            hampel_k: 7,
            butter_order: 3,
            butter_fc: 0.1,
            fir_taps: 31,
            fir_fc: 0.1,
            spec_method: "welch".into(),
            window: "hann".into(),
            nperseg: 64,
        }
    }
}

#[derive(Deserialize)]
struct EngineOut {
    ok: Option<bool>,
    error: Option<String>,
    metrics_path: Option<String>,
    signal_path: Option<String>,
    spectrum_path: Option<String>,
}

#[derive(Deserialize, Default)]
struct SignalStats {
    raw_mean: f64,
    raw_std: f64,
    proc_mean: f64,
    proc_std: f64,
}

#[derive(Deserialize, Default)]
struct Features {
    max_delta: f64,
    auc: f64,
    max_slope: f64,
}

#[derive(Deserialize, Default)]
struct ClsRes {
    acc: Option<f64>,
    f1: Option<f64>,
}

#[derive(Deserialize, Default)]
pub struct Metrics {
    pub dataset: String,
    pub rec_name: String,
    pub rec_idx: usize,
    pub n_recs: usize,
    pub channel: String,
    pub channel_idx: usize,
    pub fs: f64,
    pub label: String,
    pub n_samples: usize,
    #[serde(default)]
    pub flags: Vec<String>,
    #[serde(default)]
    signal: SignalStats,
    #[serde(default)]
    features: Features,
    #[serde(default)]
    classification: ClsRes,
}

pub fn find_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("engine.py").exists() {
                return anc.to_path_buf();
            }
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for anc in cwd.ancestors() {
        if anc.join("engine.py").exists() {
            return anc.to_path_buf();
        }
    }
    PathBuf::from("D:/Semester 5/results/sps_enose")
}

fn python_exe() -> String {
    let p = "C:/Users/MSI-PC/AppData/Local/Programs/Python/Python312/python.exe";
    if Path::new(p).exists() {
        p.to_string()
    } else {
        "python".to_string()
    }
}

fn load_csv_3(path: &str) -> Vec<[f64; 3]> {
    let Ok(txt) = fs::read_to_string(path) else {
        return vec![];
    };
    txt.lines()
        .skip(1)
        .filter_map(|l| {
            let mut it = l.split(',');
            let a = it.next()?.trim().parse::<f64>().ok()?;
            let b = it.next()?.trim().parse::<f64>().ok()?;
            let c = it.next()?.trim().parse::<f64>().ok()?;
            Some([a, b, c])
        })
        .collect()
}

fn load_csv_2(path: &str) -> Vec<[f64; 2]> {
    let Ok(txt) = fs::read_to_string(path) else {
        return vec![];
    };
    txt.lines()
        .skip(1)
        .filter_map(|l| {
            let mut it = l.split(',');
            let a = it.next()?.trim().parse::<f64>().ok()?;
            let b = it.next()?.trim().parse::<f64>().ok()?;
            Some([a, b])
        })
        .collect()
}

pub fn execute_pipeline(root: &Path, params: &Params) -> Result<RunResult, String> {
    let params_path = root.join("results").join("current_params.json");
    fs::create_dir_all(root.join("results")).map_err(|e| e.to_string())?;
    let p_json = serde_json::to_string_pretty(params).map_err(|e| e.to_string())?;
    fs::write(&params_path, p_json).map_err(|e| e.to_string())?;

    let engine_py = root.join("engine.py");
    let out = Command::new(python_exe())
        .arg(&engine_py)
        .arg(&params_path)
        .current_dir(root)
        .output()
        .map_err(|e| format!("gagal jalankan python: {}", e))?;

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let last_line = stdout.lines().rfind(|l| l.trim().starts_with('{')).unwrap_or("");
    let eo: EngineOut = serde_json::from_str(last_line)
        .map_err(|e| format!("parse output python gagal ({}):\nstdout: {}\nstderr: {}", e, stdout, stderr))?;

    if let Some(err) = eo.error {
        return Err(err);
    }
    if !eo.ok.unwrap_or(false) {
        return Err(format!("python gagal: {}", stdout));
    }

    let sig_csv = eo.signal_path.ok_or("signal_path kosong")?;
    let spec_csv = eo.spectrum_path.ok_or("spectrum_path kosong")?;
    let metrics_path = eo.metrics_path.ok_or("metrics_path kosong")?;
    let m_txt = fs::read_to_string(&metrics_path).map_err(|e| e.to_string())?;
    let metrics: Metrics = serde_json::from_str(&m_txt).map_err(|e| e.to_string())?;

    let title = format!(
        "{} | {} | ch={} | filter={}",
        metrics.dataset, metrics.rec_name, metrics.channel, params.filter_type
    );
    let gp_dir = root.join("results").join("gnuplot");
    let (sig_png, spec_png) = gnuplot::render_plots(
        &sig_csv,
        &spec_csv,
        &gp_dir.to_string_lossy(),
        &title,
    )?;

    let sig_pts = load_csv_3(&sig_csv);
    let spec_pts = load_csv_2(&spec_csv);

    Ok(RunResult {
        metrics,
        sig_pts,
        spec_pts,
        sig_png,
        spec_png,
    })
}

pub struct RunResult {
    pub metrics: Metrics,
    pub sig_pts: Vec<[f64; 3]>,
    pub spec_pts: Vec<[f64; 2]>,
    pub sig_png: String,
    pub spec_png: String,
}

#[derive(PartialEq)]
enum ViewTab {
    Gnuplot,
    Interactive,
}

struct App {
    params: Params,
    use_fs_override: bool,
    fs_val: f64,
    result: Option<RunResult>,
    status: String,
    tab: ViewTab,
    render_seq: u64,
    worker: BackgroundWorker,
    auto_apply: bool,
    style_initialized: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        let _root = find_root();
        let mut worker = BackgroundWorker::new();
        let params = Params::default();
        worker.request(params.clone());

        Self {
            params,
            use_fs_override: false,
            fs_val: 1.0,
            result: None,
            status: "Memuat dataset pertama di background...".into(),
            tab: ViewTab::Gnuplot,
            render_seq: 0,
            worker,
            auto_apply: true,
            style_initialized: false,
        }
    }

    fn apply_custom_style(&self, ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.window_rounding = egui::Rounding::same(8.0);
        visuals.menu_rounding = egui::Rounding::same(6.0);
        visuals.selection.bg_fill = egui::Color32::from_rgb(31, 119, 180);
        visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(28, 30, 38);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(38, 42, 52);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(52, 58, 72);
        visuals.widgets.active.bg_fill = egui::Color32::from_rgb(64, 128, 200);
        ctx.set_visuals(visuals);
    }

    fn trigger_run(&mut self) {
        self.params.fs_override = if self.use_fs_override {
            Some(self.fs_val.max(0.001))
        } else {
            None
        };
        self.status = "Memproses DSP & GNUplot di background...".into();
        self.worker.request(self.params.clone());
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.style_initialized {
            self.apply_custom_style(ctx);
            self.style_initialized = true;
        }
        if let Some(res_result) = self.worker.poll() {
            match res_result {
                Ok(res) => {
                    self.render_seq += 1;
                    self.status = format!(
                        "OK (#{}) — {} [{}] ch={}",
                        self.render_seq, res.metrics.dataset, res.metrics.rec_name, res.metrics.channel
                    );
                    if let Some(prev) = &self.result {
                        ctx.forget_image(&format!("file://{}", prev.sig_png.replace('\\', "/")));
                        ctx.forget_image(&format!("file://{}", prev.spec_png.replace('\\', "/")));
                    }
                    self.result = Some(res);
                }
                Err(e) => {
                    self.status = format!("ERROR: {}", e);
                }
            }
        }

        ctx.request_repaint();

        egui::TopBottomPanel::top("top_status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("SPS E-Nose Modular Dashboard");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.worker.is_busy {
                        ui.spinner();
                        ui.colored_label(egui::Color32::YELLOW, "Memproses (Background)...");
                    } else {
                        ui.colored_label(egui::Color32::GREEN, "Idle (60 FPS Stabil)");
                    }
                });
            });
        });

        egui::SidePanel::left("controls").min_width(320.0).show(ctx, |ui| {
            ui.add_space(4.0);
            ui.checkbox(&mut self.auto_apply, "Auto-Apply saat parameter berubah");
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.collapsing("📁 1. Pemilihan Dataset & Sinyal", |ui| {
                    ui.label("Dataset (8 Publik):");
                    let mut changed = false;
                    egui::ComboBox::from_id_salt("ds_combo")
                        .selected_text(&self.params.dataset)
                        .show_ui(ui, |ui| {
                            for &d in DATASETS {
                                if ui.selectable_value(&mut self.params.dataset, d.to_string(), d).changed() {
                                    self.params.rec_idx = 0;
                                    self.params.channel_idx = 0;
                                    changed = true;
                                }
                            }
                        });

                    if ui.add(egui::Slider::new(&mut self.params.rec_limit, 1..=50).text("Max Rekaman")).changed() {
                        changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.params.rec_idx, 0..=49).text("Record Index")).changed() {
                        changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.params.channel_idx, 0..=55).text("Channel Index")).changed() {
                        changed = true;
                    }

                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut self.use_fs_override, "Override Fs (Hz)").changed() {
                            changed = true;
                        }
                        if self.use_fs_override {
                            if ui.add(egui::DragValue::new(&mut self.fs_val).speed(0.1).range(0.01..=1000.0)).changed() {
                                changed = true;
                            }
                        }
                    });
                    if changed && self.auto_apply && !self.worker.is_busy {
                        self.trigger_run();
                    }
                });

                ui.separator();
                ui.collapsing("⚙️ 2. Baseline & Filter DSP", |ui| {
                    let mut changed = false;
                    ui.label("Baseline Correction:");
                    if egui::ComboBox::from_id_salt("base_combo")
                        .selected_text(&self.params.baseline)
                        .show_ui(ui, |ui| {
                            for &b in BASELINES {
                                if ui.selectable_value(&mut self.params.baseline, b.to_string(), b).changed() {
                                    changed = true;
                                }
                            }
                        }).inner.is_some() {}

                    if ui.add(egui::Slider::new(&mut self.params.n_base, 0..=50).text("n_base sampel")).changed() {
                        changed = true;
                    }

                    ui.add_space(4.0);
                    ui.label("Filter & Konvolusi:");
                    if egui::ComboBox::from_id_salt("flt_combo")
                        .selected_text(&self.params.filter_type)
                        .show_ui(ui, |ui| {
                            for &f in FILTERS {
                                if ui.selectable_value(&mut self.params.filter_type, f.to_string(), f).changed() {
                                    changed = true;
                                }
                            }
                        }).inner.is_some() {}

                    match self.params.filter_type.as_str() {
                        "moving_average" => {
                            if ui.add(egui::Slider::new(&mut self.params.filter_m, 1..=51).text("M (lebar)")).changed() {
                                changed = true;
                            }
                        }
                        "gaussian" => {
                            if ui.add(egui::Slider::new(&mut self.params.filter_sigma, 0.3..=10.0).text("sigma")).changed() {
                                changed = true;
                            }
                        }
                        "savgol" => {
                            if ui.add(egui::Slider::new(&mut self.params.savgol_w, 3..=51).step_by(2.0).text("window (ganjil)")).changed() {
                                changed = true;
                            }
                            if self.params.savgol_w % 2 == 0 {
                                self.params.savgol_w += 1;
                            }
                            if ui.add(egui::Slider::new(&mut self.params.savgol_p, 1..=5).text("orde polinomial")).changed() {
                                changed = true;
                            }
                            if self.params.savgol_p >= self.params.savgol_w {
                                self.params.savgol_p = self.params.savgol_w.saturating_sub(1);
                            }
                        }
                        "hampel" => {
                            if ui.add(egui::Slider::new(&mut self.params.hampel_k, 3..=31).step_by(2.0).text("k (ganjil)")).changed() {
                                changed = true;
                            }
                        }
                        "butter_lp" => {
                            if ui.add(egui::Slider::new(&mut self.params.butter_order, 1..=6).text("Order")).changed() {
                                changed = true;
                            }
                            if ui.add(egui::Slider::new(&mut self.params.butter_fc, 0.001..=0.49).text("fc (Hz)")).changed() {
                                changed = true;
                            }
                        }
                        "fir_lp" => {
                            if ui.add(egui::Slider::new(&mut self.params.fir_taps, 5..=101).step_by(2.0).text("numtaps")).changed() {
                                changed = true;
                            }
                            if ui.add(egui::Slider::new(&mut self.params.fir_fc, 0.001..=0.49).text("fc (Hz)")).changed() {
                                changed = true;
                            }
                        }
                        _ => {}
                    }

                    if changed && self.auto_apply && !self.worker.is_busy {
                        self.trigger_run();
                    }
                });

                ui.separator();
                ui.collapsing("📈 3. Analisis Spektral", |ui| {
                    let mut changed = false;
                    if egui::ComboBox::from_id_salt("spec_combo")
                        .selected_text(&self.params.spec_method)
                        .show_ui(ui, |ui| {
                            for &s in SPEC_METHODS {
                                if ui.selectable_value(&mut self.params.spec_method, s.to_string(), s).changed() {
                                    changed = true;
                                }
                            }
                        }).inner.is_some() {}

                    if egui::ComboBox::from_id_salt("win_combo")
                        .selected_text(&self.params.window)
                        .show_ui(ui, |ui| {
                            for &w in WINDOWS {
                                if ui.selectable_value(&mut self.params.window, w.to_string(), w).changed() {
                                    changed = true;
                                }
                            }
                        }).inner.is_some() {}

                    if ui.add(egui::Slider::new(&mut self.params.nperseg, 8..=512).text("nperseg")).changed() {
                        changed = true;
                    }

                    if changed && self.auto_apply && !self.worker.is_busy {
                        self.trigger_run();
                    }
                });

                ui.add_space(12.0);
                let btn = ui.add_sized(
                    [ui.available_width(), 36.0],
                    egui::Button::new(egui::RichText::new("🚀 Eksekusi & Plot (Manual)").strong()),
                );
                if btn.clicked() && !self.worker.is_busy {
                    self.trigger_run();
                }

                ui.add_space(8.0);
                ui.label(egui::RichText::new(&self.status).small());
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, ViewTab::Gnuplot, "🖼️ Output GNUplot (PNG Publikasi)");
                ui.selectable_value(&mut self.tab, ViewTab::Interactive, "⚡ Plot Interaktif (egui_plot)");
            });
            ui.separator();

            let Some(res) = &self.result else {
                ui.centered_and_justified(|ui| {
                    ui.spinner();
                    ui.label("Memproses data di background...");
                });
                return;
            };

            let m = &res.metrics;
            ui.horizontal_wrapped(|ui| {
                ui.strong(format!("Dataset: {}", m.dataset));
                ui.label(format!("| Rekaman: {} [{}/{}]", m.rec_name, m.rec_idx + 1, m.n_recs));
                ui.label(format!("| Kanal: {} (#{}), N={}, fs={:.3} Hz", m.channel, m.channel_idx, m.n_samples, m.fs));
                ui.label(format!("| Label: {}", m.label));
                if let (Some(acc), Some(f1)) = (m.classification.acc, m.classification.f1) {
                    ui.label(format!("| CV Acc={:.1}%, F1={:.3}", acc * 100.0, f1));
                }
            });
            ui.label(format!(
                "Statistik Sinyal: Raw(μ={:.2}, σ={:.2}) -> Proc(μ={:.2}, σ={:.2}) | Fitur: max_Δ={:.2}, AUC={:.1}, slope={:.2}",
                m.signal.raw_mean, m.signal.raw_std, m.signal.proc_mean, m.signal.proc_std,
                m.features.max_delta, m.features.auc, m.features.max_slope
            ));
            if !m.flags.is_empty() {
                ui.colored_label(egui::Color32::YELLOW, format!("Flags/Catatan: {}", m.flags.join("; ")));
            }
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                ViewTab::Gnuplot => {
                    if let Ok(sig_bytes) = fs::read(&res.sig_png) {
                        let img = egui::Image::from_bytes(
                            format!("bytes://{}_{}", res.sig_png, self.render_seq),
                            sig_bytes,
                        );
                        ui.add(img.max_width(ui.available_width()));
                    } else {
                        ui.label("Gagal membaca signal.png");
                    }
                    ui.add_space(8.0);
                    if let Ok(spec_bytes) = fs::read(&res.spec_png) {
                        let img = egui::Image::from_bytes(
                            format!("bytes://{}_{}", res.spec_png, self.render_seq),
                            spec_bytes,
                        );
                        ui.add(img.max_width(ui.available_width()));
                    } else {
                        ui.label("Gagal membaca spectrum.png");
                    }
                }
                ViewTab::Interactive => {
                    let raw_line = Line::new(PlotPoints::from_iter(res.sig_pts.iter().map(|p| [p[0], p[1]])))
                        .name("Raw (Asli)");
                    let proc_line = Line::new(PlotPoints::from_iter(res.sig_pts.iter().map(|p| [p[0], p[2]])))
                        .name("Processed (Hasil DSP)");
                    Plot::new("sig_plot")
                        .height(280.0)
                        .legend(Legend::default())
                        .show(ui, |plot_ui| {
                            plot_ui.line(raw_line);
                            plot_ui.line(proc_line);
                        });
                    ui.add_space(8.0);
                    let spec_line = Line::new(PlotPoints::from_iter(
                        res.spec_pts.iter().map(|p| [p[0], p[1].max(1e-18).log10()]),
                    ))
                    .name("log10(PSD)");
                    Plot::new("spec_plot")
                        .height(280.0)
                        .legend(Legend::default())
                        .show(ui, |plot_ui| {
                            plot_ui.line(spec_line);
                        });
                }
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--selftest") {
        let root = find_root();
        for ds in DATASETS {
            let mut p = Params::default();
            p.dataset = ds.to_string();
            p.rec_limit = 3;
            match execute_pipeline(&root, &p) {
                Ok(res) => {
                    assert!(Path::new(&res.sig_png).exists(), "signal.png hilang untuk {}", ds);
                    assert!(Path::new(&res.spec_png).exists(), "spectrum.png hilang untuk {}", ds);
                    println!(
                        "SELFTEST OK: {:<12} N={:<4} fs={:.3} pngs OK",
                        ds, res.metrics.n_samples, res.metrics.fs
                    );
                }
                Err(e) => {
                    eprintln!("SELFTEST FAIL [{}]: {}", ds, e);
                    std::process::exit(1);
                }
            }
        }
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 820.0]),
        ..Default::default()
    };
    eframe::run_native(
        "SPS E-Nose Dashboard (Python DSP + Rust egui + GNUplot)",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}
