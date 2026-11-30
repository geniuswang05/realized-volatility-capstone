"""Build the literature review: number citations (ACM style), then render PDF and DOCX.

Citations in lit_review.md are written as {{key}} or {{key1, key2}}. References are
numbered in alphabetical order of first-author surname, as ACM-Reference-Format does.

Usage: python3 build.py   (needs pandoc and Google Chrome)
"""
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
OUT = SRC.parent
NAME = "DS_Information_or_Architecture"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# (sort key, ACM-format entry). Markdown italics mark the venue.
REFS = {
    "andersen1998": ("andersen torben 1998", "Torben G. Andersen and Tim Bollerslev. 1998. Answering the Skeptics: Yes, Standard Volatility Models Do Provide Accurate Forecasts. *International Economic Review* 39, 4 (1998), 885–905. https://doi.org/10.2307/2527343"),
    "abdl2003": ("andersen torben 2003", "Torben G. Andersen, Tim Bollerslev, Francis X. Diebold, and Paul Labys. 2003. Modeling and Forecasting Realized Volatility. *Econometrica* 71, 2 (2003), 579–625. https://doi.org/10.1111/1468-0262.00418"),
    "bollerslev1986": ("bollerslev tim 1986", "Tim Bollerslev. 1986. Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics* 31, 3 (1986), 307–327. https://doi.org/10.1016/0304-4076(86)90063-1"),
    "bouthillier2021": ("bouthillier xavier 2021", "Xavier Bouthillier, Pierre Delaunay, Mirko Bronzi, Assya Trofimov, Brennan Nichyporuk, Justin Szeto, Nazanin Mohammadi Sepahvand, Edward Raff, Kanika Madan, Vikram Voleti, Samira Ebrahimi Kahou, Vincent Michalski, Tal Arbel, Chris Pal, Gaël Varoquaux, and Pascal Vincent. 2021. Accounting for Variance in Machine Learning Benchmarks. In *Proceedings of Machine Learning and Systems (MLSys 2021)*, Vol. 3. https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html"),
    "branco2024": ("branco rafael 2024", "Rafael R. Branco, Alexandre Rubesam, and Mauricio Zevallos. 2024. Forecasting Realized Volatility: Does Anything Beat Linear Models? *Journal of Empirical Finance* 78 (2024), 101524. https://doi.org/10.1016/j.jempfin.2024.101524"),
    "chassot2026": ("chassot jonathan 2026", "Jonathan Chassot and Francesco Audrino. 2026. HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of Machine Learning. *International Journal of Forecasting* 42, 2 (2026), 330–343. https://doi.org/10.1016/j.ijforecast.2025.06.003"),
    "christensen2023": ("christensen kim 2023", "Kim Christensen, Mathias Siggaard, and Bezirgen Veliyev. 2023. A Machine Learning Approach to Volatility Forecasting. *Journal of Financial Econometrics* 21, 5 (2023), 1680–1727. https://doi.org/10.1093/jjfinec/nbac020"),
    "corsi2009": ("corsi fulvio 2009", "Fulvio Corsi. 2009. A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics* 7, 2 (2009), 174–196. https://doi.org/10.1093/jjfinec/nbp001"),
    "dm1995": ("diebold francis 1995", "Francis X. Diebold and Roberto S. Mariano. 1995. Comparing Predictive Accuracy. *Journal of Business & Economic Statistics* 13, 3 (1995), 253–263. https://doi.org/10.1080/07350015.1995.10524599"),
    "dubinsky2019": ("dubinsky andrew 2019", "Andrew Dubinsky, Michael Johannes, Andreas Kaeck, and Norman J. Seeger. 2019. Option Pricing of Earnings Announcement Risks. *The Review of Financial Studies* 32, 2 (2019), 646–687. https://doi.org/10.1093/rfs/hhy060"),
    "ge2023": ("ge wenbo 2023", "Wenbo Ge, Pooia Lalbakhsh, Leigh Isai, Artem Lenskiy, and Hanna Suominen. 2023. Neural Network–Based Financial Volatility Forecasting: A Systematic Review. *ACM Computing Surveys* 55, 1, Article 14 (2023). https://doi.org/10.1145/3483596"),
    "hhs2012": ("hansen peter huang 2012", "Peter Reinhard Hansen, Zhuo Huang, and Howard Howan Shek. 2012. Realized GARCH: A Joint Model for Returns and Realized Measures of Volatility. *Journal of Applied Econometrics* 27, 6 (2012), 877–906. https://doi.org/10.1002/jae.1234"),
    "hln2011": ("hansen peter lunde 2011", "Peter R. Hansen, Asger Lunde, and James M. Nason. 2011. The Model Confidence Set. *Econometrica* 79, 2 (2011), 453–497. https://doi.org/10.3982/ECTA5771"),
    "lim2021": ("lim bryan 2021", "Bryan Lim, Sercan Ö. Arık, Nicolas Loeff, and Tomas Pfister. 2021. Temporal Fusion Transformers for Interpretable Multi-Horizon Time Series Forecasting. *International Journal of Forecasting* 37, 4 (2021), 1748–1764. https://doi.org/10.1016/j.ijforecast.2021.03.012"),
    "deepvol2024": ("moreno-pino fernando 2024", "Fernando Moreno-Pino and Stefan Zohren. 2024. DeepVol: Volatility Forecasting from High-Frequency Data with Dilated Causal Convolutions. *Quantitative Finance* 24, 8 (2024), 1105–1127. https://doi.org/10.1080/14697688.2024.2387222"),
    "patton2011": ("patton andrew 2011", "Andrew J. Patton. 2011. Volatility Forecast Comparison Using Imperfect Volatility Proxies. *Journal of Econometrics* 160, 1 (2011), 246–256. https://doi.org/10.1016/j.jeconom.2010.03.034"),
    "petrosino2025": ("petrosino lorenzo 2025", "Lorenzo Petrosino, Luca Bacco, Giuliano Salvati, Mario Merone, and Marco Papi. 2025. A GARCH-Temporal Fusion Transformer Model for the Volatility Prediction of Exchange Traded Funds. *Neural Computing and Applications* 37, 26 (2025), 21435–21458. https://doi.org/10.1007/s00521-025-11468-z"),
    "souto2024": ("souto hugo 2024", "Hugo Gobato Souto and Amir Moradi. 2024. Can Transformers Transform Financial Forecasting? *China Finance Review International* (2024). https://doi.org/10.1108/CFRI-01-2024-0032"),
    "zhang2024": ("zhang chao 2024", "Chao Zhang, Yihuang Zhang, Mihai Cucuringu, and Zhongmin Qian. 2024. Volatility Forecasting with Machine Learning and Intraday Commonality. *Journal of Financial Econometrics* 22, 2 (2024), 492–530. https://doi.org/10.1093/jjfinec/nbad005"),
    "zhang2003": ("zhang g peter 2003", "G. Peter Zhang. 2003. Time Series Forecasting Using a Hybrid ARIMA and Neural Network Model. *Neurocomputing* 50 (2003), 159–175. https://doi.org/10.1016/S0925-2312(01)00702-0"),
}

CSS = """
@page { size: A4; margin: 2.3cm 2.4cm; }
html { font-family: "Times New Roman", Times, serif; font-size: 11pt; line-height: 1.28; color: #000; background: #fff; }
body { margin: 0; max-width: none; }
header#title-block-header { text-align: center; margin-bottom: 14pt; }
h1.title { font-size: 15.5pt; line-height: 1.22; margin: 0 0 6pt; }
p.subtitle { font-size: 11pt; margin: 0 0 4pt; }
p.author { font-size: 10.5pt; margin: 0; }
h1 { font-size: 13pt; margin: 13pt 0 5pt; }
h2 { font-size: 11.5pt; margin: 10pt 0 4pt; }
h1, h2 { break-after: avoid; page-break-after: avoid; }
p { margin: 0 0 5pt; text-align: justify; hyphens: auto; }
ol { margin: 2pt 0 5pt; padding-left: 18pt; }
li { margin-bottom: 3pt; text-align: justify; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; line-height: 1.18; margin: 4pt 0 9pt;
        border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; page-break-inside: avoid; }
caption { caption-side: top; text-align: left; font-size: 9.5pt; margin-bottom: 4pt; }
th { border-bottom: 0.6pt solid #000; text-align: left; padding: 2pt 4pt; vertical-align: bottom; }
td { padding: 2pt 4pt; vertical-align: top; }
tbody tr:last-child td { border-top: 0.6pt solid #000; }
.refs p { font-size: 9.5pt; line-height: 1.22; padding-left: 22pt; text-indent: -22pt; margin-bottom: 3pt; text-align: left; }
a { color: inherit; text-decoration: none; }
"""


def number_citations(text):
    cited = set(re.findall(r"[A-Za-z0-9\-]+", " ".join(re.findall(r"\{\{([^}]*)\}\}", text))))
    unknown = cited - REFS.keys()
    if unknown:
        sys.exit(f"Unknown citation keys: {sorted(unknown)}")
    unused = REFS.keys() - cited
    if unused:
        sys.exit(f"References never cited: {sorted(unused)}")
    order = sorted(REFS, key=lambda k: REFS[k][0])
    num = {k: i + 1 for i, k in enumerate(order)}

    def repl(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        return "[" + ", ".join(str(n) for n in sorted(num[k] for k in keys)) + "]"

    body = re.sub(r"\{\{([^}]*)\}\}", repl, text)
    refs = "\n\n".join(f"\\[{num[k]}\\] {REFS[k][1]}" for k in order)
    return body + "\n\n# References\n\n::: refs\n" + refs + "\n:::\n"


def main():
    md = number_citations((SRC / "lit_review.md").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "doc.md").write_text(md)
        (tmp / "style.css").write_text(CSS)
        subprocess.run(["pandoc", "doc.md", "-s", "--embed-resources", "--css", "style.css",
                        "--metadata", "pagetitle=Literature Review", "-o", "doc.html"],
                       cwd=tmp, check=True)
        pdf = OUT / (NAME + ".pdf")
        pdf.unlink(missing_ok=True)
        # Headless Chrome writes the PDF but does not always exit, so stop it once the file is done.
        chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                                   f"--user-data-dir={tmp / 'chrome'}", f"--print-to-pdf={pdf}",
                                   (tmp / "doc.html").as_uri()],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        last = -1
        for _ in range(120):
            time.sleep(0.5)
            size = pdf.stat().st_size if pdf.exists() else -1
            if chrome.poll() is not None or (size > 0 and size == last):
                break
            last = size
        if chrome.poll() is None:
            os.killpg(chrome.pid, signal.SIGTERM)
        if not pdf.exists():
            sys.exit("Chrome did not write the PDF")
        subprocess.run(["pandoc", "doc.md", "-o", str(OUT / (NAME + ".docx"))], cwd=tmp, check=True)
        (SRC / "build_numbered.md").write_text(md)
    print("wrote", OUT / (NAME + ".pdf"), "and", OUT / (NAME + ".docx"))


if __name__ == "__main__":
    main()
