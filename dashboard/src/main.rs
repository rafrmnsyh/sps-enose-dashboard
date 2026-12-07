mod gnuplot;

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

#[derive(Serialize, Clone)]
struct Params {
    dataset: String,
    rec_idx: usize,
    rec_limit: usize,
    channel_idx: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    fs_override: Option<f64>,
    baseline: String,
    n_base: usize,
    filter_type: String,
    filter_M: usize,
    filter_sigma: f64,
    savgol_w: usize,
    savgol_p: usize,
    hampel_k: usize,
    butter_order: usize,
    butter_fc: f64,
    fir_taps: usize,
    fir_fc: f64,
    spec_method: String,
    window: String,
    nperseg: usize,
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
            filter_M: 5,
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
    mean: f64,
    max_delta: f64,
    min_delta: f64,
    auc: f64,
    max_slope: f64,
}

#[derive(Deserialize, Default)]
struct ClsRes {
    acc: Option<f64>,
    f1: Option<f64>,
    model: Option<String>,
}

#[derive(Deserialize, Default)]
struct Metrics {
    dataset: String,
    rec_name: String,
    rec_idx: usize,
    n_recs: usize,
    channel: String,
    channel_idx: usize,
    fs: f64,
    label: String,
    n_samples: usize,
    nan_replaced: usize,
    #[serde(default)]
    flags: Vec<String>,
    #[serde(default)]
    signal: SignalStats,
    #[serde(default)]
    features: Features,
    #[serde(default)]
    classification: ClsRes,
}

fn find_root() -> PathBuf {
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

fn execute_pipeline(root: &Path, params: &Params) -> Result<RunResult, String> {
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

struct RunResult {
    metrics: Metrics,
    sig_pts: Vec<[f64; 3]>,
    spec_pts: Vec<[f64; 2]>,
    sig_png: String,
    spec_png: String,
}

#[derive(PartialEq)]
enum ViewTab {
    Gnuplot,
    Interactive,
}

struct App {
    root: PathBuf,
    params: Params,
    use_fs_override: bool,
    fs_val: f64,
    result: Option<RunResult>,
    status: String,
    tab: ViewTab,
    render_seq: u64,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        let root = find_root();
        let params = Params::default();
        let mut app = Self {
            root,
            params,
            use_fs_override: false,
            fs_val: 1.0,
            result: None,
            status: "Siap. Klik 'Proses & Plot'.".into(),
            tab: ViewTab::Gnuplot,
            render_seq: 0,
        };
        app.run_now(&cc.egui_ctx);
        app
    }

    fn run_now(&mut self, ctx: &egui::Context) {
        self.params.fs_override = if self.use_fs_override {
            Some(self.fs_val.max(0.001))
        } else {
            None
        };
        if let Some(prev) = &self.result {
            ctx.forget_image(&format!("file://{}", prev.sig_png.replace('\\', "/")));
            ctx.forget_image(&format!("file://{}", prev.spec_png.replace('\\', "/")));
        }
        match execute_pipeline(&self.root, &self.params) {
            Ok(res) => {
                self.render_seq += 1;
                self.status = format!(
                    "OK (#{}) — {} [{}] ch={}",
                    self.render_seq, res.metrics.dataset, res.metrics.rec_name, res.metrics.channel
                );
                self.result = Some(res);
            }
            Err(e) => {
                self.status = format!("ERROR: {}", e);
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::SidePanel::left("controls").min_width(290.0).show(ctx, |ui| {
            ui.heading("Parameter DSP E-Nose");
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label("Dataset (8 publik):");
                egui::ComboBox::from_id_salt("ds_combo")
                    .selected_text(&self.params.dataset)
                    .show_ui(ui, |ui| {
                        for &d in DATASETS {
                            if ui.selectable_value(&mut self.params.dataset, d.to_string(), d).changed() {
                                self.params.rec_idx = 0;
                                self.params.channel_idx = 0;
                            }
                        }
                    });

                ui.add(egui::Slider::new(&mut self.params.rec_limit, 1..=50).text("Max Rekaman (CV)"));
                ui.add(egui::Slider::new(&mut self.params.rec_idx, 0..=49).text("Record Index"));
                ui.add(egui::Slider::new(&mut self.params.channel_idx, 0..=55).text("Channel Index"));

                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.use_fs_override, "Override Fs (Hz)");
                    if self.use_fs_override {
                        ui.add(egui::DragValue::new(&mut self.fs_val).speed(0.1).range(0.01..=1000.0));
                    }
                });

                ui.separator();
                ui.label("Baseline Correction:");
                egui::ComboBox::from_id_salt("base_combo")
                    .selected_text(&self.params.baseline)
                    .show_ui(ui, |ui| {
                        for &b in BASELINES {
                            ui.selectable_value(&mut self.params.baseline, b.to_string(), b);
                        }
                    });
                ui.add(egui::Slider::new(&mut self.params.n_base, 0..=50).text("n_base sampel"));

                ui.separator();
                ui.label("Filter & Konvolusi:");
                egui::ComboBox::from_id_salt("flt_combo")
                    .selected_text(&self.params.filter_type)
                    .show_ui(ui, |ui| {
                        for &f in FILTERS {
                            ui.selectable_value(&mut self.params.filter_type, f.to_string(), f);
                        }
                    });

                match self.params.filter_type.as_str() {
                    "moving_average" => {
                        ui.add(egui::Slider::new(&mut self.params.filter_M, 1..=51).text("M (lebar)"));
                    }
                    "gaussian" => {
                        ui.add(egui::Slider::new(&mut self.params.filter_sigma, 0.3..=10.0).text("sigma"));
                    }
                    "savgol" => {
                        ui.add(egui::Slider::new(&mut self.params.savgol_w, 3..=51).step_by(2.0).text("window (ganjil)"));
                        if self.params.savgol_w % 2 == 0 {
                            self.params.savgol_w += 1;
                        }
                        ui.add(egui::Slider::new(&mut self.params.savgol_p, 1..=5).text("orde polinomial"));
                        if self.params.savgol_p >= self.params.savgol_w {
                            self.params.savgol_p = self.params.savgol_w.saturating_sub(1);
                        }
                    }
                    "hampel" => {
                        ui.add(egui::Slider::new(&mut self.params.hampel_k, 3..=31).step_by(2.0).text("k (ganjil)"));
                    }
                    "butter_lp" => {
                        ui.add(egui::Slider::new(&mut self.params.butter_order, 1..=6).text("Order"));
                        ui.add(egui::Slider::new(&mut self.params.butter_fc, 0.001..=0.49).text("fc (Hz)"));
                    }
                    "fir_lp" => {
                        ui.add(egui::Slider::new(&mut self.params.fir_taps, 5..=101).step_by(2.0).text("numtaps"));
                        ui.add(egui::Slider::new(&mut self.params.fir_fc, 0.001..=0.49).text("fc (Hz)"));
                    }
                    _ => {}
                }

                ui.separator();
                ui.label("Analisis Spektral (DFT/Welch/STFT):");
                egui::ComboBox::from_id_salt("spec_combo")
                    .selected_text(&self.params.spec_method)
                    .show_ui(ui, |ui| {
                        for &s in SPEC_METHODS {
                            ui.selectable_value(&mut self.params.spec_method, s.to_string(), s);
                        }
                    });
                egui::ComboBox::from_id_salt("win_combo")
                    .selected_text(&self.params.window)
                    .show_ui(ui, |ui| {
                        for &w in WINDOWS {
                            ui.selectable_value(&mut self.params.window, w.to_string(), w);
                        }
                    });
                ui.add(egui::Slider::new(&mut self.params.nperseg, 8..=512).text("nperseg"));

                ui.add_space(10.0);
                if ui.button("Proses & Plot (Python + GNUplot)").clicked() {
                    self.run_now(ctx);
                }
                ui.add_space(6.0);
                ui.label(egui::RichText::new(&self.status).small());
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, ViewTab::Gnuplot, "Output GNUplot (PNG)");
                ui.selectable_value(&mut self.tab, ViewTab::Interactive, "Plot Interaktif (egui_plot)");
            });
            ui.separator();

            let Some(res) = &self.result else {
                ui.label("Belum ada hasil.");
                return;
            };

            let m = &res.metrics;
            ui.horizontal_wrapped(|ui| {
                ui.strong(format!("Dataset: {}", m.dataset));
                ui.label(format!("| Rekaman: {} ({}/{})", m.rec_name, m.rec_idx + 1, m.n_recs));
                ui.label(format!("| Kanal: {} (#{}), N={}, fs={:.3} Hz", m.channel, m.channel_idx, m.n_samples, m.fs));
                ui.label(format!("| Label: {}", m.label));
                if let (Some(acc), Some(f1)) = (m.classification.acc, m.classification.f1) {
                    ui.label(format!("| CV Acc={:.2}%, F1={:.3}", acc * 100.0, f1));
                }
            });
            ui.label(format!(
                "Statistik: Raw(mean={:.3}, std={:.3}) -> Proc(mean={:.3}, std={:.3}) | Fitur: max_delta={:.3}, auc={:.2}, max_slope={:.3}",
                m.signal.raw_mean, m.signal.raw_std, m.signal.proc_mean, m.signal.proc_std,
                m.features.max_delta, m.features.auc, m.features.max_slope
            ));
            if !m.flags.is_empty() {
                ui.colored_label(egui::Color32::YELLOW, format!("Flags: {}", m.flags.join("; ")));
            }
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                ViewTab::Gnuplot => {
                    let uri1 = format!("file://{}", res.sig_png.replace('\\', "/"));
                    let uri2 = format!("file://{}", res.spec_png.replace('\\', "/"));
                    ui.add(egui::Image::new(&uri1).max_width(ui.available_width()));
                    ui.add_space(8.0);
                    ui.add(egui::Image::new(&uri2).max_width(ui.available_width()));
                }
                ViewTab::Interactive => {
                    let raw_line = Line::new(PlotPoints::from_iter(res.sig_pts.iter().map(|p| [p[0], p[1]])))
                        .name("Raw");
                    let proc_line = Line::new(PlotPoints::from_iter(res.sig_pts.iter().map(|p| [p[0], p[2]])))
                        .name("Processed");
                    Plot::new("sig_plot")
                        .height(260.0)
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
                        .height(260.0)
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
