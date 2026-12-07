"""YAML configuration loading into dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml


@dataclass
class SignalStageConfig:
    """One named cut in the SIMP MC staged-efficiency chain."""
    name: str
    selection: str


@dataclass
class Eps2ScanConfig:
    """Auto-generate lifetime-reweighted signal yields for a grid of ε² values.

    cτ [mm] = 8.109×10⁻⁸ / (ε² × m_A' [MeV])
    Weight per event: base_weight × gen_length_mm × exp(−Δz/(βγ·cτ)) / (βγ·cτ)
    where Δz = z_true − target_z_mm.

    Requires ``ap_mass`` to be set on the parent SampleConfig.
    """
    eps2_values: List[float] = field(default_factory=list)
    z_branch: str = "true_ap.vtx_z_"
    betagamma_branch: str = "true_ap_betagamma"
    gen_length_mm: float = 1500.0
    target_z_mm: float = -1.1
    base_weight: str = "weight"
    analytic: bool = False  # when True, compute yields purely from Eq. 4 (no MC arrays needed)
    # SIMP staged-efficiency: psum window and sequential named cuts
    psum_branch: str = "psum"
    signal_psum_min: Optional[float] = None  # lower bound; None = no psum cut on MC
    signal_psum_max: Optional[float] = None  # upper bound; None = no psum cut on MC
    signal_stages: List["SignalStageConfig"] = field(default_factory=list)


@dataclass
class WeightScanEntry:
    """One entry in a per-sample weight scan (label + weight expression).

    Used by :attr:`SampleConfig.weight_scan` to describe multiple logically
    identical samples that differ only in their event weight.  The sample's
    ROOT files are loaded once; the weight array is re-evaluated cheaply for
    each entry without touching disk again.
    """
    label: str
    weight: str
    color: str = ""                  # matplotlib color; leave empty to auto-assign from cycle
    epsilon_sq: Optional[float] = None  # ε² for Eq. 4 signal scaling in ABCD


@dataclass
class SimpConfig:
    """Dark sector parameters for SIMP signal MC reweighting.

    Used when ``SampleConfig.signal_type == "simp"``.  Branch names and
    generator parameters (z_branch, betagamma_branch, gen_length_mm,
    target_z_mm, base_weight) are taken from the sample's ``eps2_scan``
    block so there is no duplication.
    """
    alpha_d: float = 0.01           # dark sector coupling constant α_D
    vd_mass_ratio: float = 0.6      # m_V_D / m_A'  (benchmark: 0.6)
    pid_mass_ratio: float = 0.3333  # m_π_D / m_A'  (benchmark: 1/3)


@dataclass
class SampleConfig:
    name: str
    directory: Union[str, List[str]] = ""
    sample_type: str = "background"  # "data", "background", "signal"
    label: str = ""
    color: str = "black"
    weight: str = "1.0"
    scale: float = 1.0
    lumi_scale: bool = False  # if True, compute weight from summary.json
    tree: str = ""  # per-sample override
    selection: str = ""  # per-sample selection applied above region cuts
    rad_frac_role: str = ""  # "numerator" or "denominator" for radiative fraction
    aliases: Dict[str, str] = field(default_factory=dict)  # per-sample alias overrides (merged over global aliases)
    derive_smearing: bool = True  # if False, plot resolution but skip smearing derivation for this sample
    show_scale: bool = False      # if True, include this sample in the scale correction panel
    ap_mass: Optional[float] = None    # A' pole mass [GeV]; triggers Eq. 4 signal scaling when set
    epsilon_sq: Optional[float] = None  # ε² coupling; required alongside ap_mass
    run_min: Optional[int] = None      # inclusive lower bound on run number (data only)
    run_max: Optional[int] = None      # inclusive upper bound on run number (data only)
    exclude_runs: List[int] = field(default_factory=list)  # run numbers to skip entirely
    runs: List[int] = field(default_factory=list)  # if set, keep only these run numbers
    # Multiple weight scenarios sharing the same ROOT data (load once, weight N times).
    # When non-empty, weight_scan_exprs() iterates over these instead of the default weight.
    weight_scan: List[WeightScanEntry] = field(default_factory=list)
    eps2_scan: Optional["Eps2ScanConfig"] = None
    signal_type: str = "aprime"          # "aprime" or "simp"
    simp: Optional["SimpConfig"] = None  # dark sector params; required when signal_type="simp"
    # Pseudo-data injection: when True, this signal sample's (base-weighted) counts are
    # added to the data sample's ABCD region counts (A, B, C, D) before the estimate is run.
    # The scale factor is chosen so that the injected signal in region A equals
    # inject_nsig_sigma × √(N_bkg_A) at the mass bin closest to ap_mass (or the
    # single mass bin when running a single-point ABCD).  No lifetime reweighting is applied.
    inject_as_pseudo_data: bool = False
    inject_nsig_sigma: float = 5.0  # target excess in units of Poisson σ = √N_bkg_A

    def __post_init__(self):
        # Normalize directory to a list
        if isinstance(self.directory, str):
            self.directories = [self.directory]
        else:
            self.directories = list(self.directory)
        if not self.label:
            self.label = self.name
        if self.sample_type not in ("data", "background", "signal"):
            raise ValueError(
                f"Invalid sample_type '{self.sample_type}' for sample '{self.name}'. "
                "Must be 'data', 'background', or 'signal'."
            )
        if self.rad_frac_role and self.rad_frac_role not in ("numerator", "denominator"):
            raise ValueError(
                f"Invalid rad_frac_role '{self.rad_frac_role}' for sample '{self.name}'. "
                "Must be 'numerator', 'denominator', or empty."
            )


@dataclass
class RegionConfig:
    name: str
    selection: str
    label: str = ""
    is_scaling_region: bool = False  # if True, used as preselection for Eq. 4 signal scaling

    def __post_init__(self):
        if not self.label:
            self.label = self.name


@dataclass
class HistogramConfig:
    name: str
    variable: str
    bins: int = 50
    x_min: float = 0.0
    x_max: float = 1.0
    x_label: str = ""
    y_label: str = "Events"
    log_y: bool = False
    # Optional 2D fields — if y_variable is set, this is a 2D histogram
    y_variable: str = ""
    y_bins: int = 50
    y_min: float = 0.0
    y_max: float = 1.0
    y_label_2d: str = ""  # y-axis label for 2D (y_label is repurposed as "Events" for 1D)
    tool_variable_name: str = ""  # track variable name for TrackSmearingTool binned lookup (e.g. "tanLambda")
    # Optional explicit bin edges for the x / y slicing axes. When set they
    # override bins/x_min/x_max (resp. y_bins/y_min/y_max) and enable non-uniform
    # (e.g. wider-in-the-tails) binning. Used by the 2D smearing map.
    x_edges: List[float] = field(default_factory=list)
    y_edges: List[float] = field(default_factory=list)
    # Optional 3D fields — if z_variable is set, x and y are BOTH slicing axes
    # and z is the fitted axis (2D smearing map: fit z per (x, y) cell).
    z_variable: str = ""
    z_bins: int = 50
    z_min: float = 0.0
    z_max: float = 1.0
    z_label_3d: str = ""  # label of the fitted (z) quantity, e.g. "$p$ [GeV]"
    y_top_scale: float = 1.0  # multiply auto top y-limit by this factor (e.g. 5.0 adds headroom for legend)
    normalize_by_mean: Union[bool, str] = False
    # Divide the measured variable by a per-sample scale before filling, so each
    # sample centers at 1 and only the resolution (width) remains. For 2D the
    # y_variable is normalized per x-slice. Set the (y_)range around 1 (e.g.
    # 0.6-1.4) and fit_range in the same normalized units.
    #   true / "mean" → divide by the arithmetic mean (pulled off-peak by tails)
    #   "fit"         → divide by the fitted Gaussian peak (centers the peak at 1)


@dataclass
class FitConfig:
    function: str = "exponential"  # "exponential" or "gaussian"
    sample: Union[str, List[str]] = ""  # which sample(s) to fit
    x_min: float = None            # fit range (defaults to histogram range)
    x_max: float = None
    p0: List[float] = field(default_factory=list)  # initial parameters [A, lambda]
    color: str = "red"
    show_params: bool = True       # display fit result text on plot
    core_sigma: Optional[float] = None  # gaussian: iteratively refit within mu +- core_sigma*sigma
    param_scale: float = 1.0       # multiply displayed mu/sigma/lambda (e.g. 1000 for GeV -> MeV)
    param_units: str = ""          # unit string appended to displayed params (e.g. "MeV")
    json_output: str = ""          # if set, merge fit parameters into this JSON (keyed plot/region/hist)
    center: bool = False           # overlay: shift each fitted sample so its fitted mu is at 0 (reported mu unchanged)

    def __post_init__(self):
        # Normalize sample to a list
        if isinstance(self.sample, str):
            self.samples = [self.sample] if self.sample else []
        else:
            self.samples = list(self.sample)


@dataclass
class SmearingConfig:
    data_sample: str
    mc_sample: str
    smearing_type: str = "absolute"  # "absolute" or "relative"
    fit_range: List[float] = field(default_factory=list)  # [min, max] for Y-axis Gaussian fit
    sigma_range: float = 1.5         # iterative window half-width in sigmas (overridden when core_fraction is set)
    core_fraction: Optional[float] = None  # if set, fit only the central fraction (e.g. 0.70); seeds window from percentiles
    json_output: str = ""            # path for JSON output; empty = no JSON
    top_region: str = ""             # region name for top-volume tracks
    bot_region: str = ""             # region name for bot-volume tracks
    tool_json_output: str = ""       # path for TrackSmearingTool-compatible JSON
    tool_section: str = ""           # section name in tool JSON (e.g. "pSmearing", "omegaSmearing")
    extra_samples: List[str] = field(default_factory=list)  # additional samples overlaid on fit plots (no smearing derived)
    scale_panel: bool = True           # if False, suppress the scale correction panel entirely
    scale_reference: Optional[float] = None  # None → divide by beam_energy (show μ/E_beam, line at 1);
                                             # float → show μ directly, reference line at this value (e.g. 0.0 for z0)


@dataclass
class BinnedConfig:
    """Configuration for binned comparison plots (variable distribution in bins of bin_variable)."""
    variable: str               # expression for x-axis (e.g. alias "ele_z0")
    bin_variable: str           # expression to bin in (e.g. alias "ele_tanl")
    bin_edges: List[float]      # edges of the bins in bin_variable
    bins: int = 80              # number of histogram bins on x-axis
    x_min: float = -2.0
    x_max: float = 2.0
    x_label: str = ""
    bin_label: str = ""         # label for the bin variable shown in panel titles
    label: str = ""             # extra label shown on the plots (e.g. "Electron", "Positron")
    normalize: bool = True      # normalize each histogram to unit area
    log_y: bool = False
    ratio_y_min: float = 0.5
    ratio_y_max: float = 1.5
    selection: str = ""         # additional event selection applied before binning
    json_output: str = ""       # path to write run-by-run fit results JSON; empty = no output
    json_key_prefix: str = ""   # prefix for JSON keys, e.g. "ele" → keys "ele_top", "ele_bot"


@dataclass
class ANNConfig:
    """Configuration for ANN-based signal/background scoring.

    When set on the global Config, the ANN score is computed per-event and
    injected into the data dict under ``score_variable`` before region
    selections are evaluated.  Region selections can then reference
    ``ann_score > 0.9`` (or whichever name / threshold you choose).
    """
    model_path: str                    # path to PyTorch .pt state-dict file
    scaler_path: str                   # path to sklearn .pkl or numpy .npz scaler
    score_variable: str = "ann_score"  # variable name available in selections


@dataclass
class LumiProjectionConfig:
    """One luminosity projection for the ABCD validation study.

    Specify either ``directory`` (observed data available; lumi computed dynamically)
    or ``scale_factor`` (projection only; no data to compare against).
    """
    label: str
    color: str = "blue"
    linestyle: str = "--"
    # Option A — directory-based: load observed N_A and compute lumi from files
    directory: str = ""
    lumi_file: str = ""      # overrides global lumi_file for this projection
    # Option B — scale-factor-based: project without observed data
    scale_factor: float = 0.0  # multiply reference luminosity by this factor


@dataclass
class ABCDAuxConfig:
    """One aux-variable histogram produced alongside an ABCD plot.

    Regions in the parent plot are treated as base regions.  For each bin of
    *bins* the system synthesises a child RegionConfig that appends
    ``(variable >= lo) & (variable < hi)`` to the base selection, runs the
    ABCD machinery, and integrates the result into a single histogram bin.
    """
    variable: str                           # expression for the aux variable (e.g. "psum")
    bins: List[float] = field(default_factory=list)  # bin edges (N+1 values for N bins)
    label: str = ""                         # x-axis label for the histogram


@dataclass
class SignalNormConfig:
    """Configuration for the signal normalization step (plot_type: signal_norm).

    Computes expected signal yields in a user-defined normalization region and
    writes the results to a JSON file. Downstream steps (signal_overlay, abcd)
    can read this JSON instead of recomputing signal normalization.
    """
    mass_variable: str                         # expression for invariant mass
    mass_scan_min: float = 0.060               # GeV: start of mass scan
    mass_scan_max: float = 0.180               # GeV: end of mass scan (inclusive)
    mass_scan_step: float = 0.010              # GeV: step between mass bin centers
    mass_window_half_width: float = 0.0005     # GeV: signal window = center ± half_width
    norm_region: str = ""                      # region used for Eq. 4 N_data counting; default = first listed
    output_json: str = "signal_norm.json"      # path to write JSON output
    use_cached: bool = True                    # if True and output_json exists, skip computation
    scaling_rad_frac: Optional[Union[float, str]] = None     # overrides global scaling_rad_frac
    scaling_rad_acceptance: Optional[Union[float, str]] = None  # overrides global scaling_rad_acceptance


@dataclass
class SignalOverlayConfig:
    """Configuration for signal overlay plots (plot_type: signal_overlay).

    Signal is loaded from MC files, lifetime-weighted for each eps2 in eps2_values,
    and scaled so its integral in [mass_to_show ± half_width] equals the Eq. 4
    expected yield read from signal_norm_json.  Data and background MC are
    taken from the standard histogram pipeline results (norm_region, no mass cut).
    """
    signal_norm_json: str                      # path to signal_norm JSON (Step 1 output)
    eps2_values: List[float] = field(default_factory=list)  # ε² values to overlay
    eps2_to_show: Optional[float] = None       # single ε²; ignored when eps2_values is set
    mass_to_show: Optional[float] = None       # GeV; defaults to each signal sample's ap_mass
    mass_variable: str = ""                    # overrides JSON meta mass_variable if set


@dataclass
class CutYieldConfig:
    """Configuration for cut-integrated yield plots (plot_type: cut_yield).

    At each bin position i the y-value is the integral of the histogram
    from bin i to the last bin ("right") or from the first bin to bin i
    ("left").  Use "right" to show "events passing cut > x" and "left"
    for "events passing cut < x".
    """
    direction: str = "right"  # "right" or "left"

    def __post_init__(self):
        if self.direction not in ("right", "left"):
            raise ValueError(
                f"Invalid cut_yield direction '{self.direction}'. Must be 'right' or 'left'."
            )


@dataclass
class L1L1RunStudyConfig:
    """Configuration for the run-dependent isL1L1 efficiency study (plot_type: l1l1_run_study).

    Plots the expected prompt-A' signal yield as a function of run number under two
    methods (see examples/config_l1l1_run_study_120.yaml):

      * Method A (MC efficiency): the data dN/dm is counted in the *baseline* region
        (no isL1L1) and the resulting Eq. 4 yield is multiplied by a flat, run-independent
        isL1L1 efficiency measured on the signal A' MC sample.
      * Method B (data-absorbed): the data dN/dm is counted in the *l1l1* region (baseline
        & isL1L1) so the run-dependent data inefficiency is baked into dN/dm; no MC
        efficiency is applied.

    The baseline and l1l1 regions must differ only by the isL1L1 requirement for the
    Method-B / Method-A ratio to equal the clean data/MC isL1L1 efficiency ratio.
    """
    mass_variable: str                          # expression for invariant mass
    baseline_region: str                        # region name (no isL1L1) for Method-A data count + eff denominator
    l1l1_region: str                            # region name (baseline & isL1L1) for Method-B + eff numerator
    signal_sample: str                          # signal A' MC sample used to measure eff_MC(isL1L1)
    rad_sample: str = ""                         # radiative SM MC sample; enables Method C = Method B × (eff_sig/eff_rad)
    ap_mass: float = 0.120                       # GeV: A' pole mass (mass window center)
    mass_window_half_width: float = 0.0025       # GeV: signal window = ap_mass ± half_width; δm = 2·hw
    eps2: float = 1.0e-8                          # ε² used in the Eq. 4 prefactor (common to both methods)
    rad_frac: Optional[Union[float, str]] = None  # f_rad; float or expr in m [GeV]; defaults to global scaling_rad_frac
    data_sample: str = ""                        # data sample name; defaults to plot.data_sample / first data sample
    output_json: str = "l1l1_run_study.json"     # path to write JSON output
    show_ratio: bool = True                      # if True, draw a lower Method-B / Method-A ratio panel
    per_lumi: bool = True                        # if True, divide dN/dm by per-run luminosity (events / GeV / pb^-1)
    ratio_y_min: Optional[float] = None          # lower B/A panel limit; None = autoscale
    ratio_y_max: Optional[float] = None          # upper B/A panel limit; None = autoscale


@dataclass
class XYScatterConfig:
    """Configuration for a generic 2D histogram scatter plot (plot_type: xy_scatter)."""
    x_variable: str              # expression for x-axis
    y_variable: str              # expression for y-axis
    x_label: str = "x"
    y_label: str = "y"
    x_min: Optional[float] = None  # auto from 1st/99th percentile if None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None
    x_bins: int = 100
    y_bins: int = 100


@dataclass
class TailMapConfig:
    """Config for plot_type: tail_map — a 2D map of peak-normalized momentum
    (p / p_peak) versus an arbitrary quantity, to study where the radiative tail
    (p / p_peak < 1) comes from. The y variable is divided by the per-sample
    fitted Gaussian peak (data-derived, so it cannot be an expression)."""
    x_variable: str                          # expression for the x-axis quantity
    x_label: str = "x"
    x_min: Optional[float] = None            # auto from 0.5/99.5 percentile if None
    x_max: Optional[float] = None
    x_bins: int = 60
    p_variable: str = "sqrt(track_px**2 + track_py**2 + track_pz**2)"  # momentum expression
    y_label: str = "$p / p_{\\rm peak}$"
    y_min: float = 0.7
    y_max: float = 1.3
    y_bins: int = 60
    sample: str = ""                         # sample to plot; default = first of plot.samples
    min_column_entries: int = 20             # blank x-columns with fewer entries (avoids low-stat artifacts)
    column_normalize: bool = True            # normalize each x-column to unit area (conditional density)
    log_color: bool = False                  # log color scale
    profile: bool = True                     # overlay per-column median + 16/84% quantile lines
    cmap: str = "viridis"


@dataclass
class ABCDConfig:
    mass_variable: str                      # expression for invariant mass
    z_variable: str                         # expression for vertex Z position
    mass_scan_min: float = 0.03             # GeV: start of mass scan
    mass_scan_max: float = 0.20             # GeV: end of mass scan (inclusive)
    mass_scan_step: float = 0.005           # GeV: step between mass bin centers
    mass_window_half_width: float = 0.005   # GeV: signal window = center ± half_width
    sideband_gap: float = 0.002             # GeV: gap from signal window edge to sideband
    sideband_width: float = 0.010           # GeV: width of each sideband (low + high)
    z_signal_min: float = 10.0              # mm: Z signal region lower bound
    z_signal_max: float = 100.0             # mm: Z signal region upper bound
    z_control_min: float = 2.0              # mm: Z control region lower bound
    z_control_max: float = 5.0              # mm: Z control region upper bound
    x_label: str = "$m_{e^+e^-}$ [GeV]"    # mass axis label
    log_y: bool = True                      # log scale on the y-axis
    show_mc_components: bool = False        # if True, draw individual MC process lines
    # --- mass-dependent window sizing ---
    # When mass_resolution contains an entry for the current region, the fixed
    # mass_window_half_width / sideband_gap / sideband_width fields are replaced by:
    #   SR half-width  = sr_sigmas  * sigma(m)
    #   gap            = gap_sigmas * sigma(m)
    #   sideband width = sb_sigmas  * sigma(m)
    # where sigma(m) is evaluated from the expression string (variable: m in GeV).
    sr_sigmas: float = 1.5                  # signal region half-width in units of sigma
    gap_sigmas: float = 0.5                 # gap between SR edge and sideband, in sigma
    sb_sigmas: float = 3.0                  # sideband width in units of sigma
    mass_resolution: Dict[str, str] = field(default_factory=dict)  # region → sigma(m) expression
    lumi_projections: List[LumiProjectionConfig] = field(default_factory=list)
    json_output: str = ""  # path to write per-mass-bin results JSON; empty = no output
    blind: bool = False   # when True, region-A observed counts are never plotted or written to JSON
    # --- signal normalization region ---
    # Name of a region (defined in the global regions list) to use as the
    # reference for Eq. 4 signal normalization.  N_data and N_mc are both
    # counted in this region (mass window applied, no z cut).  When empty,
    # the ABCD region itself is used (default / tighter behaviour).
    signal_norm_region: str = ""
    # --- mass window size systematic scan ---
    # List of signal-window half-widths [GeV] to evaluate alongside the nominal.
    # For each hw value the signal yield is recomputed using in-memory arrays
    # (no extra ROOT I/O).  Results are stored in the JSON and a comparison plot
    # is produced showing nsig vs hw for every signal sample on one figure.
    # Leave empty (default) to disable the scan entirely.
    window_scan: List[float] = field(default_factory=list)
    # Optional y-axis limits for the window-scan systematic plot (nsig/nsig_nominal).
    # When None (default), the y-axis autoscales from 0 to max*1.15.
    # Set e.g. window_scan_y_min: 0.9, window_scan_y_max: 1.1 to zoom in.
    window_scan_y_min: Optional[float] = None
    window_scan_y_max: Optional[float] = None
    # --- 2D signal yield plot (nsig vs mass and ε²) ---
    # When non-empty, produce a 2D heat map of nsig(mass, ε²) after the scan.
    # The value is used as a flag; output filename is auto-generated from region
    # name and output_format.
    signal_2d_output: str = ""
    # --- mass scan points ---
    # When True, mass centers are the sorted ap_mass values of signal samples
    # in the plot (filtered to [mass_scan_min, mass_scan_max]) rather than the
    # regular arange grid.  mass_scan_min/max are still used as bounds.
    mass_scan_from_signal_samples: bool = False
    # --- signal normalization window ---
    # When set, n_data and n_mc used in the Eq. 4 prompt-yield calculation are
    # counted in [m ± signal_norm_hw] rather than the ABCD signal-region window.
    # n_mc_a (the signal acceptance in region A) still uses the ABCD window.
    # Set to None (default) to use the ABCD window for both (original behaviour).
    signal_norm_hw: Optional[float] = None
    # --- aux variable histograms ---
    # Each entry auto-generates disjoint per-bin regions from the base regions in
    # the plot and produces a histogram of integrated ABCD / data / MC vs that variable.
    aux_histograms: List["ABCDAuxConfig"] = field(default_factory=list)
    # --- signal injection strength scan ---
    # When non-empty, run_abcd_injection_scan() iterates over these σ values and
    # records how the ABCD estimate, background bias, and pull evolve as more signal
    # is injected.  Results are written to injection_scan_json.
    # Requires at least one sample with inject_as_pseudo_data=True and ap_mass set.
    injection_sigma_scan: List[float] = field(default_factory=list)
    injection_scan_json: str = ""  # path to write injection scan JSON; empty = skip
    # --- z-binned ABCD estimate ---
    # When non-empty, the background estimate is also computed per-bin in z_variable
    # within the signal z range.  B and D remain integrated over their respective
    # control ranges; only A_i and C_i are restricted to each z bin.
    # estimate_i = N_B * N_C_i / N_D
    # Bin edges must lie within [z_signal_min, z_signal_max].
    z_bins: List[float] = field(default_factory=list)
    # --- 2D scatter / region visualisation ---
    # When non-empty, produce two per-region plots:
    #   scatter_{region}.ext        — 2D histogram (z_variable vs mass) for data
    #   scatter_abcd_{region}.ext   — same with ABCD boundary lines at each listed mass [GeV]
    scatter_mass_points: List[float] = field(default_factory=list)
    # Y-axis label for the scatter plots.  Defaults to the z_variable expression.
    z_label: str = ""


@dataclass
class PlotConfig:
    name: str
    plot_type: str  # "stack" or "overlay"
    histograms: List[str] = field(default_factory=list)
    regions: List[str] = field(default_factory=list)
    samples: List[str] = field(default_factory=list)
    data_sample: str = ""
    signal_samples: List[str] = field(default_factory=list)
    normalize: bool = False
    normalize_to_data: bool = False
    background_fractions: Dict[str, float] = field(default_factory=dict)
    signal_fractions: Dict[str, float] = field(default_factory=dict)
    output_dir: str = ""  # per-plot override; falls back to global output_dir
    show_ratio: bool = True
    show_lumi: bool = False  # stack: print the data luminosity under the HPS label
    ratio_y_min: float = 0.5
    ratio_y_max: float = 1.5
    ratio_label: str = "Data / MC"  # overlay ratio-panel y label
    fit: Optional[FitConfig] = None
    smearing: Optional[SmearingConfig] = None
    abcd: Optional[ABCDConfig] = None
    binned: Optional[BinnedConfig] = None
    signal_norm: Optional["SignalNormConfig"] = None
    signal_overlay: Optional["SignalOverlayConfig"] = None
    xy_scatter: Optional[XYScatterConfig] = None
    tail_map: Optional[TailMapConfig] = None
    cut_yield: Optional[CutYieldConfig] = None
    l1l1_run_study: Optional["L1L1RunStudyConfig"] = None

    def __post_init__(self):
        if self.plot_type not in ("stack", "overlay", "region_overlay", "rad_frac", "smearing", "abcd",
                                   "abcd_scatter", "binned", "run_trend", "signal_norm", "signal_overlay",
                                   "xy_scatter", "tail_map", "cut_yield", "l1l1_run_study"):
            raise ValueError(
                f"Invalid plot_type '{self.plot_type}' for plot '{self.name}'. "
                "Must be 'stack', 'overlay', 'region_overlay', 'rad_frac', 'smearing', 'abcd', 'binned', "
                "'run_trend', 'signal_norm', 'signal_overlay', 'xy_scatter', 'tail_map', 'cut_yield', "
                "or 'l1l1_run_study'."
            )


@dataclass
class Config:
    samples: List[SampleConfig] = field(default_factory=list)
    regions: List[RegionConfig] = field(default_factory=list)
    histograms: List[HistogramConfig] = field(default_factory=list)
    plots: List[PlotConfig] = field(default_factory=list)
    output_dir: str = "plots/"
    output_format: str = "pdf"
    tree: str = ""
    luminosity: float = 1.0
    lumi_file: Union[str, List[str]] = ""  # list → per-run lumi summed across files
    aliases: Dict[str, str] = field(default_factory=dict)
    beam_energy: Optional[float] = None  # beam energy in GeV; used for scale correction panel
    scaling_mass_variable: str = ""      # expression for invariant mass used in Eq. 4 scaling
    scaling_mass_window: float = 0.005   # half-width [GeV] of mass window for counting data events
    scaling_rad_frac: Union[float, str] = 0.05  # f_rad: float or mass-dependent expression in m [GeV] (Eq. 4)
    scaling_rad_acceptance: Optional[Union[float, str]] = None  # A_rad: radiative acceptance; when set, SIMP yields divide by this
    ann: Optional["ANNConfig"] = None    # ANN scorer config; if set, ann_score available in selections
    run_label: str = ""                  # set automatically by --per-file; used to key JSON outputs
    hit_cat_file: str = ""               # path to hit-category fraction table (run L1L1 L1L2 L2L1 L2L2 Other)
    hit_cat_ref_run: int = 0             # reference run for hit-category SF (SF = frac(run)/frac(ref))
    hit_cat_poly_order: int = -1         # degree of polynomial SF fit; -1 = use closest-run lookup
    target_lumi: Optional[float] = None  # if set, produce a second set of plots scaled to this luminosity [pb^-1]
    histograms_json: str = ""            # if set, dump all filled 1D histograms (+ lumi, sample info) to this JSON


def load_config(path: str) -> Config:
    """Load a YAML configuration file and return a Config object."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    ann_raw = raw.get("ann", None)
    config = Config(
        output_dir=raw.get("output_dir", "plots/"),
        output_format=raw.get("output_format", "pdf"),
        tree=raw.get("tree", ""),
        luminosity=raw.get("luminosity", 1.0),
        lumi_file=raw.get("lumi_file", ""),
        aliases=raw.get("aliases", {}),
        beam_energy=raw.get("beam_energy", None),
        scaling_mass_variable=raw.get("scaling_mass_variable", ""),
        scaling_mass_window=raw.get("scaling_mass_window", 0.005),
        scaling_rad_frac=raw.get("scaling_rad_frac", 0.05),
        scaling_rad_acceptance=raw.get("scaling_rad_acceptance", None),
        ann=ANNConfig(**ann_raw) if ann_raw is not None else None,
        hit_cat_file=raw.get("hit_cat_file", ""),
        hit_cat_ref_run=raw.get("hit_cat_ref_run", 0),
        hit_cat_poly_order=raw.get("hit_cat_poly_order", -1),
        target_lumi=raw.get("target_lumi", None),
        histograms_json=raw.get("histograms_json", ""),
    )

    for s in raw.get("samples", []):
        s = dict(s)
        weight_scan_raw = s.pop("weight_scan", [])
        eps2_scan_raw   = s.pop("eps2_scan", None)
        simp_raw        = s.pop("simp", None)
        sample = SampleConfig(**s)
        sample.weight_scan = [WeightScanEntry(**e) for e in weight_scan_raw]
        if eps2_scan_raw is not None:
            stages_raw = eps2_scan_raw.pop("signal_stages", [])
            sample.eps2_scan = Eps2ScanConfig(**eps2_scan_raw)
            sample.eps2_scan.signal_stages = [SignalStageConfig(**st) for st in stages_raw]
        if simp_raw is not None:
            sample.simp = SimpConfig(**simp_raw)
        if not sample.tree:
            sample.tree = config.tree
        config.samples.append(sample)

    for r in raw.get("regions", []):
        config.regions.append(RegionConfig(**r))

    for h in raw.get("histograms", []):
        config.histograms.append(HistogramConfig(**h))

    for p in raw.get("plots", []):
        fit_raw             = p.pop("fit", None)
        smearing_raw        = p.pop("smearing", None)
        abcd_raw            = p.pop("abcd", None)
        binned_raw          = p.pop("binned", None)
        signal_norm_raw     = p.pop("signal_norm", None)
        signal_overlay_raw  = p.pop("signal_overlay", None)
        xy_scatter_raw      = p.pop("xy_scatter", None)
        tail_map_raw        = p.pop("tail_map", None)
        cut_yield_raw       = p.pop("cut_yield", None)
        l1l1_run_study_raw  = p.pop("l1l1_run_study", None)
        plot = PlotConfig(**p)
        if fit_raw is not None:
            plot.fit = FitConfig(**fit_raw)
        if smearing_raw is not None:
            plot.smearing = SmearingConfig(**smearing_raw)
        if binned_raw is not None:
            plot.binned = BinnedConfig(**binned_raw)
        if signal_norm_raw is not None:
            plot.signal_norm = SignalNormConfig(**signal_norm_raw)
        if signal_overlay_raw is not None:
            plot.signal_overlay = SignalOverlayConfig(**signal_overlay_raw)
        if abcd_raw is not None:
            lumi_proj_raw = abcd_raw.pop("lumi_projections", [])
            aux_hist_raw  = abcd_raw.pop("aux_histograms", [])
            plot.abcd = ABCDConfig(**abcd_raw)
            for lp in lumi_proj_raw:
                plot.abcd.lumi_projections.append(LumiProjectionConfig(**lp))
            for ah in aux_hist_raw:
                plot.abcd.aux_histograms.append(ABCDAuxConfig(**ah))
        if xy_scatter_raw is not None:
            plot.xy_scatter = XYScatterConfig(**xy_scatter_raw)
        if tail_map_raw is not None:
            plot.tail_map = TailMapConfig(**tail_map_raw)
        if cut_yield_raw is not None:
            plot.cut_yield = CutYieldConfig(**cut_yield_raw)
        if l1l1_run_study_raw is not None:
            plot.l1l1_run_study = L1L1RunStudyConfig(**l1l1_run_study_raw)
        config.plots.append(plot)

    # Auto-populate samples for rad_frac plots from rad_frac_role annotations
    rad_frac_samples = [s.name for s in config.samples if s.rad_frac_role]
    for plot in config.plots:
        if plot.plot_type == "rad_frac" and not plot.samples:
            plot.samples = list(rad_frac_samples)

    return config
