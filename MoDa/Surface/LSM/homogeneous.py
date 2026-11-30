"""#TODO
- Purpose: Standalone homogeneous LSM module
- identify public entry points `LSMHomogeneousModule`
[Previous docstring:
Standalone homogeneous LSM module.
]
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from moda.Core.namelist import nml_field
from moda.module_registry import register_module

from .base import BaseLSMModule


@register_module
@dataclass
class LSMHomogeneousModule(BaseLSMModule):
    """#TODO
    - Purpose: Standalone homogeneous LSM configuration module
    - document fields `c_low`, `c_high`, `c_bare`, `c_water`, `c_asph`; base contract `BaseLSMModule`
    [Previous docstring:
    Standalone homogeneous LSM configuration module.
    ]

    The synthetic soil-parameter file keeps this example offline; production
    cases use the DALES van Genuchten parameter dataset.

    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from unittest.mock import patch
    >>> import xarray as xr
    >>> from moda import DefaultNamelistModule, GridDales, MachineConfig, TimeModule, dales_simulation, vars
    >>> from moda.Atmosphere import AtmosphereModule, AtmosphericProfile, lin
    >>> from moda.Surface.LSM import LSMHomogeneousModule
    >>> with TemporaryDirectory() as output:
    ...     sim = dales_simulation("homogeneous_lsm", MachineConfig(output_path=output))
    ...     _ = sim.add(DefaultNamelistModule())
    ...     _ = sim.add(GridDales(itot=16, jtot=16, kmax=20, xsize=160, ysize=160,
    ...                          kmax_soil=4, xlat=52, xlon=5, dz0=5, alpha=1))
    ...     atmosphere = AtmosphereModule()
    ...     for variable, value in ((vars.ua, 3.0), (vars.va, 0.0), (vars.thetal, 293.15),
    ...                             (vars.qt, 0.0), (vars.wa, 0.0), (vars.tke, 0.1)):
    ...         atmosphere.add(AtmosphericProfile(variable=variable, shape=lin(surf_val=value, ddz=0)))
    ...     _ = sim.add(atmosphere)
    ...     _ = sim.add(TimeModule(xyear=2025, xday=1, runtime=60))
    ...     lsm = LSMHomogeneousModule(ps=100000, z0mav=0.0001, z0hav=0.0001, albedoav=0.22,
    ...         iinterp_t=1, iinterp_theta=1, kmax_soil=4, dz_soil=[1.89, 0.72, 0.21, 0.07],
    ...         c_low=0.35, c_high=0.25, c_bare=0.30, c_water=0.05, c_asph=0.05,
    ...         z0m_low=0.05, z0m_high=0.5, z0m_bare=0.01, z0m_water=0.0002, z0m_asph=0.02,
    ...         z0h_low=0.005, z0h_high=0.05, z0h_bare=0.001, z0h_water=0.00002, z0h_asph=0.002,
    ...         lambda_s_low=0.5, lambda_s_high=0.6, lambda_s_bare=0.4, lambda_s_asph=0.7,
    ...         lambda_us_low=0.2, lambda_us_high=0.25, lambda_us_bare=0.15, lambda_us_asph=0.3,
    ...         lai_low=2.0, lai_high=4.0, rs_min_low=100, rs_min_high=80,
    ...         rs_min_bare=200, rs_min_asph=250, t_soil_p=[290, 289, 288, 287],
    ...         theta_soil_p=[0.30, 0.29, 0.28, 0.27], soil_index_p=[5, 5, 5, 5],
    ...         ar_low=3, br_low=2, ar_high=4, br_high=2.5, gD_high=0.05,
    ...         tskin_water=289, thls=293.15, lheterogeneous=False)
    ...     _ = sim.add(lsm)
    ...     soil_file = Path(output) / "soil.nc"
    ...     xr.Dataset().to_netcdf(soil_file)
    ...     with patch("moda.Surface.LSM.base.resolve_van_genuchten_path", return_value=soil_file):
    ...         sim.sim_preprocessing_pipeline()
    ...     print(sim.nml["NAMSURFACE"]["isurf"], sim.nml["NAMLSM_HOMOGENEOUS"]["c_low"])
    11 0.35
    """

    c_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="c_low",
        description="Tile fraction for low vegetation.",
        metadata={"serialize": True},
    )
    c_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="c_high",
        description="Tile fraction for high vegetation.",
        metadata={"serialize": True},
    )
    c_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="c_bare",
        description="Tile fraction for bare soil.",
        metadata={"serialize": True},
    )
    c_water: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="c_water",
        description="Tile fraction for open water.",
        metadata={"serialize": True},
    )
    c_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="c_asph",
        description="Tile fraction for asphalt/impervious surface.",
        metadata={"serialize": True},
    )
    z0m_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0m_low",
        description="Momentum roughness length for low vegetation in m.",
        metadata={"serialize": True},
    )
    z0m_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0m_high",
        description="Momentum roughness length for high vegetation in m.",
        metadata={"serialize": True},
    )
    z0m_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0m_bare",
        description="Momentum roughness length for bare soil in m.",
        metadata={"serialize": True},
    )
    z0m_water: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0m_water",
        description="Momentum roughness length for water in m.",
        metadata={"serialize": True},
    )
    z0m_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0m_asph",
        description="Momentum roughness length for asphalt in m.",
        metadata={"serialize": True},
    )
    z0h_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0h_low",
        description="Scalar roughness length for low vegetation in m.",
        metadata={"serialize": True},
    )
    z0h_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0h_high",
        description="Scalar roughness length for high vegetation in m.",
        metadata={"serialize": True},
    )
    z0h_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0h_bare",
        description="Scalar roughness length for bare soil in m.",
        metadata={"serialize": True},
    )
    z0h_water: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0h_water",
        description="Scalar roughness length for water in m.",
        metadata={"serialize": True},
    )
    z0h_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="z0h_asph",
        description="Scalar roughness length for asphalt in m.",
        metadata={"serialize": True},
    )
    lambda_s_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_s_low",
        description="Stable transfer coefficient for low vegetation.",
        metadata={"serialize": True},
    )
    lambda_s_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_s_high",
        description="Stable transfer coefficient for high vegetation.",
        metadata={"serialize": True},
    )
    lambda_s_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_s_bare",
        description="Stable transfer coefficient for bare soil.",
        metadata={"serialize": True},
    )
    lambda_s_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_s_asph",
        description="Stable transfer coefficient for asphalt.",
        metadata={"serialize": True},
    )
    lambda_us_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_us_low",
        description="Unstable transfer coefficient for low vegetation.",
        metadata={"serialize": True},
    )
    lambda_us_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_us_high",
        description="Unstable transfer coefficient for high vegetation.",
        metadata={"serialize": True},
    )
    lambda_us_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_us_bare",
        description="Unstable transfer coefficient for bare soil.",
        metadata={"serialize": True},
    )
    lambda_us_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lambda_us_asph",
        description="Unstable transfer coefficient for asphalt.",
        metadata={"serialize": True},
    )
    lai_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lai_low",
        description="Leaf area index for low vegetation.",
        metadata={"serialize": True},
    )
    lai_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="lai_high",
        description="Leaf area index for high vegetation.",
        metadata={"serialize": True},
    )
    rs_min_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="rs_min_low",
        description="Minimum stomatal resistance for low vegetation in s/m.",
        metadata={"serialize": True},
    )
    rs_min_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="rs_min_high",
        description="Minimum stomatal resistance for high vegetation in s/m.",
        metadata={"serialize": True},
    )
    rs_min_bare: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="rs_min_bare",
        description="Minimum surface resistance for bare soil in s/m.",
        metadata={"serialize": True},
    )
    rs_min_asph: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="rs_min_asph",
        description="Minimum surface resistance for asphalt in s/m.",
        metadata={"serialize": True},
    )
    t_soil_p: list[float] | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="t_soil_p",
        description="Initial homogeneous soil temperature profile in K.",
        metadata={"serialize": True},
    )
    theta_soil_p: list[float] | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="theta_soil_p",
        description="Initial homogeneous soil moisture profile in m3/m3.",
        metadata={"serialize": True},
    )
    soil_index_p: list[int] | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="soil_index_p",
        description="Initial homogeneous soil type index profile.",
        metadata={"serialize": True},
    )
    ar_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="ar_low",
        description="Root profile parameter a for low vegetation.",
        metadata={"serialize": True},
    )
    br_low: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="br_low",
        description="Root profile parameter b for low vegetation.",
        metadata={"serialize": True},
    )
    ar_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="ar_high",
        description="Root profile parameter a for high vegetation.",
        metadata={"serialize": True},
    )
    br_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="br_high",
        description="Root profile parameter b for high vegetation.",
        metadata={"serialize": True},
    )
    gD_high: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="gD_high",
        description="Vapour pressure deficit response coefficient for high vegetation.",
        metadata={"serialize": True},
    )
    tskin_water: float | None = nml_field(
        default=None,
        section="NAMLSM_HOMOGENEOUS",
        key="tskin_water",
        description="Skin temperature assigned to water tile in K.",
        metadata={"serialize": True},
    )
    thls: float | None = nml_field(
        default=None,
        section="NAMSURFACE",
        key="thls",
        required=True,
        description="Surface potential temperature in K.",
        metadata={"serialize": True, "forcing_var": "thls"},
    )

    lheterogeneous: bool = nml_field(
        default=False,
        section="NAMLSM",
        key="lheterogeneous",
        required=True,
        description="Use homogeneous LSM mode.",
        metadata={"serialize": True},
    )

    module_name: str = field(
        default="LSMHomogeneousModule", init=False, metadata={"serialize": False}
    )

    nlu: int = nml_field(
        default=6,
        init=False,
        repr=False,
        section="NAMLSM",
        key="nlu",
        metadata={"serialize": False},
    )

    def do_config(self) -> None:
        # Homogeneous LSM always uses the six fixed land-use tiles.
        self.nlu = 6

        # In homogeneous mode, every serialized setting must be explicitly provided.
        missing_fields = [
            f.name
            for f in fields(self)
            if f.init
            and f.metadata.get("serialize", False)
            and getattr(self, f.name) is None
        ]
        if missing_fields:
            raise ValueError(
                f"{self.__class__.__name__} requires all fields to be filled. Missing: {', '.join(missing_fields)}"
            )

        super().do_config()

    def prepare_calculation(self) -> None:
        for name in ("t_soil_p", "theta_soil_p", "soil_index_p"):
            values = getattr(self, name)
            if values is not None and len(values) != int(self.kmax_soil):
                raise ValueError(
                    f"{self.__class__.__name__}.{name} length ({len(values)}) must match kmax_soil ({self.kmax_soil})."
                )
