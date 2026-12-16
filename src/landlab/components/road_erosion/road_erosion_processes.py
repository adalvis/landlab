"""Landlab component for road erosion processes including 
pumping, crushing, scattering (and by default, flow rerouting)

Last updated: May 21, 2026

.. codeauthor: Amanda Alvis
"""

from landlab import Component
import numpy as np


class TruckPassErosion(Component):
    r"""Calculate sediment depths for forest road cross section layers based
    on traffic-induced, erosion-enhancing processes: pumping, crushing,
    scattering (and by default, flow rerouting).

    
    References
    ----------
    Alvis, A. D., Luce, C. H., & Istanbulluoglu, E. (2023). How does traffic 
    affect erosion of unpaved forest roads? Environmental Reviews, 31(1), 
    182–194. https://doi.org/10.1139/er-2022-0032
    """

    _name = "TruckPassErosion"

    _unit_agnostic = False
    
    _info = {
        "active__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of active layer of sediment of the road cross\
                section",
        },
        "active__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the active layer",
        },
        "active__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the active layer",
        },
        "active__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the active layer",
        },
        "active__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the active layer",
        },
        "active__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the active layer",
        },
        "ballast__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of ballast layer of the road cross section",
        },
        "ballast__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the ballast layer",
        },
        "ballast__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the ballast layer",
        },
        "ballast__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the ballast layer",
        },
        "ballast__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the ballast layer",
        },
        "ballast__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the ballast layer",
        },
        "scattering__flux": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment scattered in the surfacing layer",
        },
        "sediment__added": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment added to active layer",
        },
        "sediment__pumped": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment made available in active layer\
                    due to pumping",
        },
        "sediment__scattered": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment made available in active layer\
                    due to scattering",
        },
        "surfacing__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of surfacing layer of the road cross section",
        },
        "surfacing__depth_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of fine sediment in the surfacing layer",
        },
        "surfacing__depth_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "depth of coarse sediment in the surfacing layer",
        },
        "surfacing__mass": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of sediment in the surfacing layer",
        },
        "surfacing__mass_fines": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of fine sediment in the surfacing layer",
        },
        "surfacing__mass_coarse": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "mass of coarse sediment in the surfacing layer",
        },
        "topographic__elevation": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
    }
    
    def __init__(
        self, 
        grid, 
        centerline,
        half_width,
        full_tire,
        truck_num = 5,
        rho_s = 2650, #kg/m^3
        porosity_c = 0.35,
        porosity_f = 0.35,
        u_ps = 2.18e-4, #(10.3g/m2) converted to kg/node
        u_pb = 2.3e-6, #current best guess
        k_cs = 6e-7, #current best guess
        k_cb = 2e-7, #current best guess
        scat_loss = 8e-4, #current best guess,
        compression = 7e-4, #current best guess,
        d95 = 0.019,
        F_af0 = 0.5, #initial fraction of fines in interstitial spaces of coarse in active layer
        F_sf0 = 1,
        F_bc0 = 0.5,
        phi_limit = 0.28,
        long_var = None,          # None, "phi_limit", "F_af0", or "both"
        long_var_amp = 0.05,      # fractional amplitude (factor = 1 + amp*sin(...))
        long_var_harmonics = (4, 5),   # one harmonic per tire track
        long_var_phases = (0.0, 0.0),  # radians, one per tire track
    ):
        """Initialize TruckPassErosion.

        Parameters
        ----------
        grid : ModelGrid
            Landlab ModelGrid object
        centerline : arraylike of int
            The location of the centerline of the road surface. 
            If using a real DEM, this should be an array that has 
            been pre-extracted. If using a synthetic, rectangular 
            grid, this should be the lower boundary's center node.
        half_width : int
            Number of nodes the truck extends to either side of 
            the centerline of the road. This is dependent on the
            node spacing of the grid.
        full_tire : boolean
            Flag to indicate whether the node spacing is that of a
            full tire width or half tire width.
        truck_num : int
            Average number of trucks to pass over a road segment in a day
        u_ps : float
            Pumping rate from surfacing to active layer per truck pass [kg/truck]
        u_pb : float
            Pumping rate from ballast to surfacing per truck pass [kg/truck]
        k_cs : float
            Crushing rate per truck pass in the surfacing [kg/truck]
        k_cb : float
            Crushing rate per truck pass in the ballast [kg/truck]
        scat_loss : float
            Total amount of coarse material being scattered in the active layer
            per truck pass [kg/truck]
        compression : float
            Amount by which the soil porosity decreases [-/truck]
        phi_limit : float
            Minimum allowable porosity [-]
        long_var : str or None
            Variable to vary over time ("phi_limit", "F_af0", "F_sf0", "F_bc0", "scat_loss", "all", or None)
        long_var_amp : float
            Fractional amplitude of the oscillation
        long_var_harmonics : tuple of int
            Harmonics for the oscillation
        long_var_phases : tuple of float
            Phases for the oscillation
        """

        super().__init__(grid)
        self._area = grid.dx*grid.dy

        # Store grid and parameters
        self._grid = grid
        self._rho_s = rho_s
        self._scat_loss = scat_loss
        self._comp = compression
        self._d95 = d95
        self._F_af0 = F_af0
        self._F_sf0 = F_sf0
        self._F_bc0 = F_bc0
        self._phi_limit = phi_limit
        if long_var not in (None, "phi_limit", "F_af0", "F_sf0", "F_bc0", "scat_loss", "all"):
            raise ValueError("long_var must be None, 'phi_limit', 'F_af0', 'F_sf0', 'F_bc0', 'scat_loss' or 'all'")
        self._long_var = long_var
        self._long_amp = long_var_amp
        self._long_harm = long_var_harmonics
        self._long_phase = long_var_phases

        self._road_flag = grid.at_node["flag"]
        road = np.where(self._road_flag==1)[0]
        ditch = np.where(self._road_flag==0)[0]


        #Get porosity as fields for each layer
        if "phi_c_a" in grid.at_node:
            self._phi_c_a = grid.at_node["phi_c_a"]
        else:
            self._phi_c_a = grid.add_ones("phi_c_a", at="node", dtype=float)
            self._phi_c_a *= porosity_c
        
        if "phi_f_a" in grid.at_node:
            self._phi_f_a = grid.at_node["phi_f_a"]
        else:
            self._phi_f_a = grid.add_ones("phi_f_a", at="node", dtype=float)
            self._phi_f_a *= porosity_f

        if "phi_c_s" in grid.at_node:
            self._phi_c_s = grid.at_node["phi_c_s"]
        else:
            self._phi_c_s = grid.add_ones("phi_c_s", at="node", dtype=float)
            self._phi_c_s *= porosity_c
        
        if "phi_f_s" in grid.at_node:
            self._phi_f_s = grid.at_node["phi_f_s"]
        else:
            self._phi_f_s = grid.add_ones("phi_f_s", at="node", dtype=float)
            self._phi_f_s *= porosity_f

        if "phi_c_b" in grid.at_node:
            self._phi_c_b = grid.at_node["phi_c_b"]
        else:
            self._phi_c_b = grid.add_ones("phi_c_b", at="node", dtype=float)
            self._phi_c_b *= porosity_c

        if "phi_f_b" in grid.at_node:
            self._phi_f_b = grid.at_node["phi_f_b"]
        else:
            self._phi_f_b = grid.add_ones("phi_f_b", at="node", dtype=float)
            self._phi_f_b *= porosity_f

        self._u_ps = u_ps #already in kg/node, no conversion needed
        self._u_pb = self._phi_c_b*u_pb*(1-self._phi_f_b)*self._rho_s*self._area
        self._k_cs = self._phi_c_s*k_cs*(1-self._phi_f_s)*self._rho_s*self._area
        self._k_cb = self._phi_c_b*k_cb*(1-self._phi_f_b)*self._rho_s*self._area

        self._centerline = centerline
        self._half_width = half_width
        self._full_tire = full_tire
        
        # Get initial total sediment depth (storage)  
        # and the depth of fines/coarse  material for each layer
        self._Sa = grid.at_node["active__depth"]
        self._Ss = grid.at_node["surfacing__depth"]
        self._Sb = grid.at_node["ballast__depth"]

        # Get elevation fields
        self._topographic_elev = grid.at_node['topographic__elevation']

        if "ballast__elevation" in grid.at_node:
            self._ballast_elev = grid.at_node["ballast__elevation"]
        else:
            self._ballast_elev = grid.add_zeros(
                "ballast__elevation", at="node", dtype=float
            )
            self._ballast_elev[:] = (
                self._topographic_elev - self._Sa \
                - self._Ss
            )
        
        if "surfacing__elevation" in grid.at_node:
            self._surfacing_elev = grid.at_node["surfacing__elevation"]
        else:
            self._surfacing_elev = grid.add_zeros(
                "surfacing__elevation", at="node", dtype=float
            )
            self._surfacing_elev[:] = (
                self._topographic_elev - self._Sa
            )
        
        # Get average number of trucks per day
        self._truck_num_avg = truck_num
        # self._mass_cons = 0

        if "Faf0" in grid.at_node:
            self._F_af0 = grid.at_node["Faf0"]
        else:
            self._F_af0 = grid.add_ones("Faf0", at="node", dtype=float)
            self._F_af0 *= F_af0

        # Get depth and mass fields (if available)
        if "active__depth_coarse" in grid.at_node:
            self._Sac = grid.at_node["active__depth_coarse"]
        else:
            self._Sac = grid.add_zeros(
                "active__depth_coarse", at="node", dtype=float
            )
            self._Sac[road] = self._d95
            self._Sac[ditch] = 0

        if "active__depth_fines" in grid.at_node:
            self._Saf = grid.at_node["active__depth_fines"]
        else:
            self._Saf = grid.add_zeros(
                "active__depth_fines", at="node", dtype=float
            )

        if "active__mass_coarse" in grid.at_node:
            self._Mac = grid.at_node["active__mass_coarse"]
        else:
            self._Mac = grid.add_zeros(
                "active__mass_coarse", at="node", dtype=float
            )
            self._Mac[:] = self._Sac*(1-self._phi_c_a)*self._rho_s*self._area

        if "active__mass_fines" in grid.at_node:
            self._Maf = grid.at_node["active__mass_fines"]
            Maf_crit = self._phi_c_a[road]*self._d95*(1-self._phi_f_a[road])*self._rho_s*self._area

            (greater_than_Maf_crit,) = np.where(self._Maf[road] > Maf_crit)
            (less_than_Maf_crit,) = np.where(self._Maf[road] <= Maf_crit)

            self._Saf[less_than_Maf_crit] = self._Maf[less_than_Maf_crit]/\
                (self._phi_c_a[less_than_Maf_crit]*(1-self._phi_f_a[less_than_Maf_crit])*self._rho_s*self._area)
            self._Saf[greater_than_Maf_crit] = (self._Maf[greater_than_Maf_crit]/\
                ((1-self._phi_f_a[greater_than_Maf_crit])*self._rho_s*self._area)\
                + self._d95*((1-self._phi_c_a[greater_than_Maf_crit])/\
                (1-self._phi_f_a[greater_than_Maf_crit])))*(1/(self._phi_c_a[greater_than_Maf_crit] + 1))

            self._Sa[:] = np.maximum(self._Sac, self._Saf)
        else:
            self._Maf = grid.add_zeros(
                "active__mass_fines", at="node", dtype=float
            )
            self._Saf[road] = self._F_af0[road]*self._Sac[road]
            if self._long_var in ("F_af0", "all"):
                self._Saf[road] *= self._faf0_longitudinal_factor()
            self._Saf[ditch] = self._F_af0[ditch]*self._d95
            self._Sa[:] = np.maximum(self._Sac, self._Saf)
            self._Maf[road] = self._Saf[road]*(1-self._phi_f_a[road])*self._rho_s*self._area*self._phi_c_a[road]
            self._Maf[ditch] = self._Saf[ditch]*(1-self._phi_f_a[ditch])*self._rho_s*self._area

        # Initialize output fields
        self.initialize_output_fields()
        self._sed_added = grid.at_node["sediment__added"]
        self._sed_scat = grid.at_node["sediment__scattered"]
        self._sed_pump = grid.at_node["sediment__pumped"]

        self._Ssf = grid.at_node["surfacing__depth_fines"]
        self._Ssc = grid.at_node["surfacing__depth_coarse"]
        self._Sbf = grid.at_node["ballast__depth_fines"]
        self._Sbc = grid.at_node["ballast__depth_coarse"]	

        self._Ma = grid.at_node["active__mass"]
        self._Ms = grid.at_node["surfacing__mass"]
        self._Msf = grid.at_node["surfacing__mass_fines"]
        self._Msc = grid.at_node["surfacing__mass_coarse"]
        self._Mb = grid.at_node["ballast__mass"]
        self._Mbf = grid.at_node["ballast__mass_fines"]
        self._Mbc = grid.at_node["ballast__mass_coarse"]
        
        self._Ssc[:] = self._Ss.copy()
        self._Ssf[:] = self._F_sf0*self._Ssc
        self._Sbf[:] = self._Sb.copy()
        self._Sbc[:] = self._F_bc0*self._Sbf

        self._Ma[:] = self._Mac + self._Maf
        self._Msc[:] = self._Ssc*(1-self._phi_c_s)*self._rho_s*self._area
        self._Msf[:] = self._Ssf*(1-self._phi_f_s)*self._rho_s*self._area*self._phi_c_s
        self._Ms[:] = self._Msf + self._Msc
        self._Mbc[:] = self._Sbc*(1-self._phi_c_b)*self._rho_s*self._area*self._phi_f_b
        self._Mbf[:] = self._Sbf*(1-self._phi_f_b)*self._rho_s*self._area
        self._Mb[:] = self._Mbf + self._Mbc

    @property
    def sed_added(self):
        """The mass of fine sediment added to the active layer at
        each node"""
        return self._sed_added
    
    @property
    def sed_scattered(self):
        """The mass of fine sediment made available in the active layer at
        each node due to scattering"""
        return self._sed_scat
    
    @property
    def sed_pumped(self):
        """The mass of fine sediment added to the active layer at
        each node due to pumping"""
        return self._sed_pump

    def _row_factor(self, nodes, track_idx):
        """Sinusoidal factor 1 + amp*sin(2*pi*h*s + phase) for the given nodes,
        where s in [0,1] is the along-road position (grid row) and h/phase
        are the harmonic and phase of tire track `track_idx` (0 or 1)."""
        nrows, ncols = self._grid.shape
        rows = np.asarray(nodes) // ncols
        s = rows / max(nrows - 1, 1)
        return 1.0 + self._long_amp*np.sin(
            2*np.pi*self._long_harm[track_idx]*s + self._long_phase[track_idx])

    def _faf0_longitudinal_factor(self):
        """Per-node multiplier for the initial F_af0 (1 everywhere except
        the columns each tire track can occupy: track +/- 1 column shift)."""
        factor = np.ones(self._grid.number_of_nodes)
        center = (self._grid.nodes[:, self._centerline]
                  if np.ndim(self._centerline) == 0 else self._centerline)
        hw = self._half_width
        offs = [np.arange(-hw-3, -hw+3), np.arange(hw-2, hw+4)]  # tracks 0, 1
        for i, o in enumerate(offs):
            nodes = np.unique(np.concatenate([center + k for k in o]))
            factor[nodes] = self._row_factor(nodes, i)
        return factor

    def calc_tire_tracks(self):
        #Grab center location of road if given a node, else use the array given
        if np.ndim(self._centerline) == 0:
            self._center = self._grid.nodes[:, self._centerline]
        else:
            self._center = self._centerline

        if self._full_tire == False:
            self._center_tracks = [
                np.concatenate((self._center-self._half_width-2, self._center-self._half_width-1,\
                self._center-self._half_width, self._center-self._half_width+1)),\
                np.concatenate((self._center+self._half_width-1, self._center+self._half_width,\
                self._center+self._half_width+1, self._center+self._half_width+2))
                ]
            self._out_center_close = [
                np.concatenate((self._center-self._half_width-3, self._center-self._half_width+2,\
                    self._center-self._half_width-4, self._center-self._half_width+3,)),\
                np.concatenate((self._center+self._half_width-2,self._center+self._half_width+3,\
                    self._center+self._half_width-3, self._center+self._half_width+4,)),\
                ]
            self._out_center_far = [
                np.concatenate((self._center-self._half_width-5, self._center-self._half_width+4,\
                    self._center-self._half_width-6, self._center-self._half_width+5,)),\
                np.concatenate((self._center+self._half_width-4, self._center+self._half_width+5,\
                    self._center+self._half_width-5, self._center+self._half_width+6,)),\
            ]
            
            self._right_tracks = [self._center_tracks[0]+1, self._center_tracks[1]+1]
            self._out_right_close = [self._out_center_close[0]+1, self._out_center_close[1]+1]
            self._out_right_far = [self._out_center_far[0]+1, self._out_center_far[1]+1]

            self._left_tracks = [self._center_tracks[0]-1, self._center_tracks[1]-1]
            self._out_left_close = [self._out_center_close[0]-1, self._out_center_close[1]-1]
            self._out_left_far = [self._out_center_far[0]-1, self._out_center_far[1]-1]
            
            val = np.random.choice(["center", "right",\
                "left"])#, p = [0.50,0.25,0.25])

            if val == "center":
                self._tracks = [self._center_tracks[0], self._center_tracks[1], self._out_center_close[0],\
                    self._out_center_close[1], self._out_center_far[0], self._out_center_far[1]]
            elif val == "right":
                self._tracks = [self._right_tracks[0], self._right_tracks[1], self._out_right_close[0],\
                    self._out_right_close[1], self._out_right_far[0], self._out_right_far[1]]    
            else:
                self._tracks = [self._left_tracks[0], self._left_tracks[1], self._out_left_close[0],\
                    self._out_left_close[1], self._out_left_far[0], self._out_left_far[1]]
        
        elif self._full_tire == True:

            self._right_tracks = [np.concatenate((self._center-self._half_width+1,self._center-self._half_width)),\
                np.concatenate((self._center+self._half_width, self._center+self._half_width+1))]
            self._out_right = [np.concatenate((self._center-self._half_width+2, self._center-self._half_width-1)),\
                np.concatenate((self._center+self._half_width-1, self._center+self._half_width+2))]

            self._left_tracks = [self._right_tracks[0]-1, self._right_tracks[1]-1]
            self._out_left = [self._out_right[0]-1, self._out_right[1]-1]

            val = np.random.choice(["right", "left"], p = [0.5,0.5])

            if val == "right":
                self._tracks = [self._right_tracks[0], self._right_tracks[1], self._out_right[0],\
                    self._out_right[1]]    
            else:
                self._tracks = [self._left_tracks[0], self._left_tracks[1], self._out_left[0],\
                    self._out_left[1]]
        else:
            raise ValueError("Invalid input used for full_tire. Must be True or False.")

        return(self._tracks)

    def run_one_step(self):
        self._elev_init = self._topographic_elev.copy()
        self._ball_init = self._ballast_elev.copy()
        self._surf_init = self._surfacing_elev.copy()
        self._Ma_init = self._Ma.copy()
        self._Sa_init = self._Sa.copy()
        self._Saf_init = self._Saf.copy()
        self._Ms_init = self._Ms.copy()
        self._Ss_init = self._Ss.copy()
        self._Mb_init = self._Mb.copy()
        self._Sb_init = self._Sb.copy()
        # self.truck_num = np.random.poisson(self._truck_num_avg,1).item()
        self.truck_num = self._truck_num_avg
        
        if self.truck_num == 0:
            self.tire_tracks = self.calc_tire_tracks()
            pass
        else:
            for _ in range(self.truck_num):
                self.tire_tracks = self.calc_tire_tracks() 
                if self._full_tire == False:
                    for i in range(len(self.tire_tracks[0:2])):
                        
                        # Scattering flux + compression
                        (less_than_Sac,) = np.where(self._Saf[self.tire_tracks[0:2][i]]<\
                            self._Sac[self.tire_tracks[0:2][i]])

                        if self._long_var in ("scat_loss", "all"):
                            scat_loss = self._scat_loss*self._row_factor(
                                self.tire_tracks[0:2][i], i)[less_than_Sac]
                        else:
                            scat_loss = self._scat_loss

                        q_scat_c = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        q_scat_f = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))

                        q_scat_c[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                        self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._rho_s*self._area

                        q_scat_f[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                        self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_f_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]]*\
                                        self._rho_s*self._area

                        if self._long_var in ("phi_limit", "all"):
                            phi_limit = self._phi_limit*self._row_factor(
                                self.tire_tracks[0:2][i], i)
                        else:
                            phi_limit = self._phi_limit
                        (greater_than_phi_lim,) = np.where(self._phi_c_s[self.tire_tracks[0:2][i]] >= phi_limit)
                        self._phi_c_s[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp*\
                                        (self._Saf[self.tire_tracks[0:2][i][greater_than_phi_lim]]/\
                                        self._Sac[self.tire_tracks[0:2][i][greater_than_phi_lim]])
                        self._phi_f_s[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp*\
                                        (self._Saf[self.tire_tracks[0:2][i][greater_than_phi_lim]]/\
                                        self._Sac[self.tire_tracks[0:2][i][greater_than_phi_lim]])
                        self._phi_c_a[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp*\
                                        (self._Saf[self.tire_tracks[0:2][i][greater_than_phi_lim]]/\
                                        self._Sac[self.tire_tracks[0:2][i][greater_than_phi_lim]])
                        self._phi_f_a[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp*\
                                        (self._Saf[self.tire_tracks[0:2][i][greater_than_phi_lim]]/\
                                        self._Sac[self.tire_tracks[0:2][i][greater_than_phi_lim]])

                        self._Msc[self.tire_tracks[2:4][i]] += \
                            q_scat_c*3/4
                        self._Msc[self.tire_tracks[4:][i]] += \
                            q_scat_c*1/4
                        self._Msc[self.tire_tracks[0:2][i]] -= \
                            q_scat_c

                        self._Msf[self.tire_tracks[0:2][i]] -= \
                            q_scat_f
                        self._Maf[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_added[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_scat[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        
                        
                elif self._full_tire == True:
                    for i in range(len(self.tire_tracks[0:2])):
                        #Scattering flux
                        (less_than_Sac,) = np.where(self._Saf[self.tire_tracks[0:2][i]]<\
                            self._Sac[self.tire_tracks[0:2][i]])

                        if self._long_var in ("scat_loss", "all"):
                            scat_loss = self._scat_loss*self._row_factor(
                                self.tire_tracks[0:2][i], i)[less_than_Sac]
                        else:
                            scat_loss = self._scat_loss

                        q_scat_c = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        q_scat_f = np.zeros(len(self._Saf[self.tire_tracks[0:2][i]]))
                        
                        q_scat_c[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                         self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._rho_s*self._area

                        q_scat_f[less_than_Sac] = scat_loss*\
                                        (1 - self._Saf[self.tire_tracks[0:2][i][less_than_Sac]]/\
                                         self._Sac[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        (1-self._phi_f_a[self.tire_tracks[0:2][i][less_than_Sac]])*\
                                        self._phi_c_a[self.tire_tracks[0:2][i][less_than_Sac]]*\
                                        self._rho_s*self._area

                        if self._long_var in ("phi_limit", "all"):
                            phi_limit = self._phi_limit*self._row_factor(
                                self.tire_tracks[0:2][i], i)
                        else:
                            phi_limit = self._phi_limit
                        (greater_than_phi_lim,) = np.where(self._phi_c_s[self.tire_tracks[0:2][i]] >= phi_limit)
                        self._phi_c_s[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp
                        self._phi_f_s[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp
                        self._phi_c_a[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp
                        self._phi_f_a[self.tire_tracks[0:2][i][greater_than_phi_lim]] -= self._comp

                        self._Msc[self.tire_tracks[2:4][i]] += \
                            q_scat_c
                        self._Msc[self.tire_tracks[0:2][i]] -= \
                            q_scat_c

                        self._Msf[self.tire_tracks[0:2][i]] -= \
                            q_scat_f
                        self._Maf[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_added[self.tire_tracks[0:2][i]] += \
                            q_scat_f
                        self._sed_scat[self.tire_tracks[0:2][i]] += \
                            q_scat_f

                #Pumping fluxes (this is per truck pass)
                self._q_ps = self._u_ps*np.ones(len(self._Ms))
                self._q_pb = self._u_pb*np.ones(len(self._Mb))

                #Crushing fluxes
                self._q_cs = self._k_cs*(self._Msc/self._Ms)
                self._q_cb = self._k_cb*(self._Mbc/self._Mb)

                #update surfacing post-scatter
                self._Msc[self.tire_tracks[0:2]] -= self._q_cs[self.tire_tracks[0:2]]
                self._Msf[self.tire_tracks[0:2]] += self._q_cs[self.tire_tracks[0:2]]\
                     - self._q_ps[self.tire_tracks[0:2]]\
                     + self._q_pb[self.tire_tracks[0:2]]

                #update ballast
                self._Mbc[self.tire_tracks[0:2]] -= self._q_cb[self.tire_tracks[0:2]]
                self._Mbf[self.tire_tracks[0:2]] += self._q_cb[self.tire_tracks[0:2]] - \
                    self._q_pb[self.tire_tracks[0:2]]

                #update fines in active layer         
                self._sed_added[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                self._sed_pump[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                self._Maf[self.tire_tracks[0:2]] += self._q_ps[self.tire_tracks[0:2]]
                
                Maf_crit = self._phi_c_a*self._d95*(1-self._phi_f_a)*self._rho_s*self._area
                (greater_than_Maf_crit,) = np.where(self._Maf > Maf_crit)
                (less_than_Maf_crit,) = np.where(self._Maf <= Maf_crit)
                self._Saf[less_than_Maf_crit] = self._Maf[less_than_Maf_crit]/\
                    (self._phi_c_a[less_than_Maf_crit]*(1-self._phi_f_a[less_than_Maf_crit])*self._rho_s*self._area)
                self._Saf[greater_than_Maf_crit] = (self._Maf[greater_than_Maf_crit]/\
                    ((1-self._phi_f_a[greater_than_Maf_crit])*self._rho_s*self._area)\
                    + self._d95*((1-self._phi_c_a[greater_than_Maf_crit])/\
                    (1-self._phi_f_a[greater_than_Maf_crit])))*(1/(self._phi_c_a[greater_than_Maf_crit] + 1))
                        

                self._Ssc[:] = self._Msc/((1-self._phi_c_s)*self._rho_s*self._area)
                Msf_crit = self._phi_c_s*self._Ssc*(1-self._phi_f_s)*self._rho_s*self._area
                (greater_than_Msf_crit,) = np.where(self._Msf > Msf_crit)
                (less_than_Msf_crit,) = np.where(self._Msf <= Msf_crit)
                self._Ssf[less_than_Msf_crit] = self._Msf[less_than_Msf_crit]/\
                    (self._phi_c_s[less_than_Msf_crit]*(1-self._phi_f_s[less_than_Msf_crit])*self._rho_s*self._area)
                self._Ssf[greater_than_Msf_crit] = (self._Msf[greater_than_Msf_crit]/\
                    ((1-self._phi_f_s[greater_than_Msf_crit])*self._rho_s*self._area) \
                    + self._Ssc[greater_than_Msf_crit]*((1-self._phi_c_s[greater_than_Msf_crit])/\
                    (1-self._phi_f_s[greater_than_Msf_crit])))*(1/(self._phi_c_s[greater_than_Msf_crit] + 1))

                self._Sbf[:] = self._Mbf/((1-self._phi_f_b)*self._rho_s*self._area)
                Mbc_crit = self._phi_f_b*self._Sbf*(1-self._phi_c_b)*self._rho_s*self._area
                (greater_than_Mbc_crit,) = np.where(self._Mbc > Mbc_crit)
                (less_than_Mbc_crit,) = np.where(self._Mbc <= Mbc_crit)
                self._Sbc[less_than_Mbc_crit] = self._Mbc[less_than_Mbc_crit]/\
                    (self._phi_f_b[less_than_Mbc_crit]*(1-self._phi_c_b[less_than_Mbc_crit])*self._rho_s*self._area)
                self._Sbc[greater_than_Mbc_crit] = (self._Mbc[greater_than_Mbc_crit]/\
                    ((1-self._phi_c_b[greater_than_Mbc_crit])*self._rho_s*self._area) \
                    + self._Sbf[greater_than_Mbc_crit]*((1-self._phi_f_b[greater_than_Mbc_crit])/\
                    (1-self._phi_c_b[greater_than_Mbc_crit])))*(1/(self._phi_f_b[greater_than_Mbc_crit] + 1))

        #update outputs
        self._Mb[:] = self._Mbf + self._Mbc
        self._Ms[:] = self._Msf + self._Msc
        self._Ma[:] = self._Maf + self._Mac
        self._Sb[:] = np.maximum(self._Sbf, self._Sbc)
        self._Ss[:] = np.maximum(self._Ssf, self._Ssc)
        self._Sa[:] = np.maximum(self._Saf, self._Sac)

        self._ballast_elev += (
            self._Sb - self._Sb_init
            )

        self._surfacing_elev += (
            (self._Sb - self._Sb_init)
            + (self._Ss - self._Ss_init)
        )
        
        self._topographic_elev += (
            (self._Sb - self._Sb_init)
            + (self._Ss - self._Ss_init)
            + (self._Sa - self._Sa_init)
            )
        