use std::fs;
use std::path::Path;
use std::process::Command;

pub fn render_plots(
    signal_csv: &str,
    spectrum_csv: &str,
    out_dir: &str,
    title: &str,
) -> Result<(String, String), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir, e))?;

    let sig_png = Path::new(out_dir).join("signal.png");
    let spec_png = Path::new(out_dir).join("spectrum.png");
    let gp_path = Path::new(out_dir).join("plot.gp");

    let sig_csv_gp = signal_csv.replace('\\', "/");
    let spec_csv_gp = spectrum_csv.replace('\\', "/");
    let sig_png_gp = sig_png.to_string_lossy().replace('\\', "/");
    let spec_png_gp = spec_png.to_string_lossy().replace('\\', "/");

    let script = format!(
        r##"set datafile separator ","
set grid lw 0.5 lc rgb "#dddddd"
set key top right box opaque
set terminal pngcairo size 1100,480 enhanced font "Segoe UI,10"

set output "{sig_png_gp}"
set title "{title} - Domain Waktu (Raw vs Processed)"
set xlabel "Waktu / Tegangan [s atau V]"
set ylabel "Respons Sensor"
plot "{sig_csv_gp}" every ::1 using 1:2 with lines lw 1.2 lc rgb "#888888" title "Raw", \
     "{sig_csv_gp}" every ::1 using 1:3 with lines lw 2.0 lc rgb "#1f77b4" title "Processed"

set output "{spec_png_gp}"
set title "{title} - Spektrum Frekuensi (PSD)"
set xlabel "Frekuensi [Hz]"
set ylabel "PSD (log)"
set logscale y
plot "{spec_csv_gp}" every ::1 using 1:($2 > 1e-18 ? $2 : 1e-18) with lines lw 2.0 lc rgb "#d62728" title "PSD"
unset logscale y
"##,
        sig_png_gp = sig_png_gp,
        spec_png_gp = spec_png_gp,
        sig_csv_gp = sig_csv_gp,
        spec_csv_gp = spec_csv_gp,
        title = title.replace('"', "'"),
    );

    fs::write(&gp_path, script).map_err(|e| format!("tulis plot.gp: {}", e))?;

    let gnuplot_bin = if Path::new("C:/Program Files/gnuplot/bin/gnuplot.exe").exists() {
        "C:/Program Files/gnuplot/bin/gnuplot.exe"
    } else {
        "gnuplot"
    };

    let out = Command::new(gnuplot_bin)
        .arg(&gp_path)
        .output()
        .map_err(|e| format!("gagal jalankan gnuplot: {}", e))?;

    if !out.status.success() {
        return Err(format!(
            "gnuplot error: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok((
        sig_png.to_string_lossy().into_owned(),
        spec_png.to_string_lossy().into_owned(),
    ))
}
