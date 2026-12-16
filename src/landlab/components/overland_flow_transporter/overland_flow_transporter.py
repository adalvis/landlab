"""Landlab component for calculating shallow overland flow
sediment transport using Govers' equation (1992)

Last updated:  July 01, 2026

.. codeauthor: Amanda Alvis
"""

from landlab import Component
from landlab.components import FlowAccumulator
import numpy as np

class OverlandFlowTransporter(Component):
    """Erodes a surface with shallow overland flow using physics-based formulations 
    for entrainment and transport that can directly use sediment size distribution 
    and surface roughness. The sediment transport rate is calculated using Govers' 
    equation (1992) with shear stress partitioning.

    References:
    ----------
    Govers, G. (1992). Evaluation of transporting capacity formulae for overland 
    flow. In Overland Flow: Hydraulics and Erosion Mechanics (pp. 243–273). New 
    York: Chapman and Hall.
    """

    _name = "OverlandFlowTransporter"

    _unit_agnostic = True

    _info = {
        "sediment__mass_influx": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg/time",
            "mapping": "node",
            "doc": "Mass incoming streamwise sediment transport rate",
        },
        "sediment__mass_outflux": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "kg/time",
            "mapping": "node",
            "doc": "Mass outgoing streamwise sediment transport rate",
        },
        "flow__upstream_node_order": {
            "dtype": int,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array containing downstream-to-upstream ordered list of node IDs",
        },
        "flow__receiver_node": {
            "dtype": int,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Node array of receivers (node that receives flow from current node)",
        },
        "surface_water__discharge": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "m**3/time",
            "mapping": "node",
            "doc": "Volumetric discharge of surface water",
        },
        "topographic__elevation": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Land surface topographic elevation",
        },
        "topographic__steepest_slope": {
            "dtype": float,
            "intent": "in",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "The steepest *downhill* slope",
        },
        "active__depth": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of active layer of sediment of the road cross\
                section",
        },
        "active__depth_fines": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of fine sediment in the active layer",
        },
        "active__depth_coarse": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "m",
            "mapping": "node",
            "doc": "Depth of coarse sediment in the active layer",
        },
        "active__mass": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of active layer of sediment of the road cross\
                section",
        },
        "active__mass_fines": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of fine sediment in the active layer",
        },
        "active__mass_coarse": {
            "dtype": float,
            "intent": "inout",
            "optional": False,
            "units": "kg",
            "mapping": "node",
            "doc": "Mass of coarse sediment in the active layer",
        },
        "total__roughness": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Total Manning's roughness",
        },
        "shear_stress__partitioning": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "-",
            "mapping": "node",
            "doc": "Shear stress partitioning ratio",
        },
        "shear__stress": {
            "dtype": float,
            "intent": "out",
            "optional": False,
            "units": "Pa",
            "mapping": "node",
            "doc": "Shear stress at node",
        },

    }

    def __init__(
        self,
        grid,
        n_c=0.05,
        n_f=0.015,
        n_t_ditch=0.05,
        n_f_ditch=0.05,
        rho_w=1000,
        rho_s=2650,
        g=9.81,
        d50=2e-4,
        d50_ditch=0.001,
        tau_c=0.178,
        tau_c_ditch=0.567,
        porosity_f = 0.35,
        porosity_c = 0.35,
        longitudinal_slope = 0.125,
        d95=0.019,
        row=15,
        flow_accumulator=None,
        depression_finder=None,
    ):
        """Initialize OverlandFlowTransporter.
        
        Parameters
        ----------
        grid : ModelGrid
            Landlab ModelGrid object
        n_c : float
            The Manning's roughness of the surface's coarse material
        n_f : float
            The Manning's roughness of the surface's fine material
        rho_w : int
            The density of water [kg/m^3]
        rho_s : int
            The density of sediment [kg/m^3]
        g : float
            Acceleration of gravity [m/s^2]
        d50 : float
            The median grain size (d50) of the surface's material [m]
        tau_c : float
            The critical shear stress required to move sediment [Pa]
        tau_c_ditch : float
            The critical shear stress required to move sediment in the ditch [Pa]
        """

        super().__init__(grid)
        self._area = grid.dx*grid.dy
        
        # Parameters
        self._n_c = n_c
        self._n_f = n_f
        self._n_t_ditch = n_t_ditch
        self._n_f_ditch = n_f_ditch
        self._rho_w = rho_w
        self._rho_s = rho_s
        self._g = g
        self._d50 = d50
        self._d50_ditch = d50_ditch
        self._tau_c = tau_c
        self._tau_c_ditch = tau_c_ditch
        self._longitudinal_slope = longitudinal_slope
        self._d95 = d95
        self._row = row
        self._fa = flow_accumulator
        self._df = depression_finder
        
        # Fields and arrays
        self._topographic_elev = grid.at_node["topographic__elevation"]
        self._discharge = grid.at_node["surface_water__discharge"]
        self._slope = grid.at_node["topographic__steepest_slope"]
        self._node_stack= grid.at_node["flow__upstream_node_order"]
        self._receiver_node = grid.at_node["flow__receiver_node"]
        self._Sa = grid.at_node["active__depth"]
        self._Saf = grid.at_node["active__depth_fines"]
        self._Sac = grid.at_node["active__depth_coarse"]
        self._Ma = grid.at_node["active__mass"]
        self._Maf = grid.at_node["active__mass_fines"]
        self._Mac = grid.at_node["active__mass_coarse"]
        self._road_flag = grid.at_node["flag"]

        if "phi_c_a" in grid.at_node:
            self._phi_c_a = grid.at_node["phi_c_a"]
        else:
            self._phi_c_a = grid.add_ones(
                "phi_c_a", at="node", dtype=float
            )
            self._phi_c_a *= porosity_c
        
        if "phi_f_a" in grid.at_node:
            self._phi_f_a = grid.at_node["phi_f_a"]
        else:
            self._phi_f_a = grid.add_ones(
                "phi_f_a", at="node", dtype=float
            )
            self._phi_f_a *= porosity_f
        
        super().initialize_output_fields()
        self.f_s = grid.at_node["shear_stress__partitioning"]
        self.n_t = grid.at_node["total__roughness"]
        self.shear_stress = grid.at_node["shear__stress"]
        self.sediment_influx = grid.at_node["sediment__mass_influx"]
        self.sediment_outflux = grid.at_node["sediment__mass_outflux"]

        self.Maf_plot = [self._Maf[self.grid.nodes[self._row, 9:]]/self._Mac[self.grid.nodes[self._row, 9:]]]
        self.t_plot = [0]

    @property
    def mannings_n(self):
        """Manning's roughness at each node"""
        return self.n_t

#%%
    ## ======================================================
    ## Calculate differential
    ## ======================================================
    def dmdt(self, Maf, dt):
        z_init = self._topographic_elev.copy()
        E = np.zeros(self.grid.number_of_nodes)

        # Define unit discharge for calculations
        self._unit_discharge = self._Q0 / self.grid.dx

        # Smallest allowable slope to prevent div by 0
        slope_min = 1e-8*np.ones(len(self._slope))
        self._slope_safe = np.maximum(self._S0, slope_min)
        
        road = np.where(self._road_flag==1)[0]
        ditch = np.where(self._road_flag==0)[0]
        is_side = None

        self.sediment_influx[:] = 0
        sediment_influx = self.sediment_influx.copy()
        sediment_outflux = self.sediment_outflux.copy()
        
        ## ======================================================
        ## Step 1: Calculate transport capacity and 
        ## shear stress for ditch line
        ## ======================================================
        if ditch.size > 0:
            self.n_t[ditch] = self._n_t_ditch

            K_ditch = 10**(-4.348) / (self._d50_ditch**0.811)

            rows = self.grid.node_y[ditch]
            _, inv = np.unique(rows, return_inverse=True)
            n_rows = inv.max() + 1

            Q_nodes = self._Q0[ditch]
            S_nodes = self._slope_safe[ditch]

            # channel total = thalweg discharge in each row
            Q_max = np.zeros(n_rows)
            np.maximum.at(Q_max, inv, Q_nodes)
            Q_row = Q_max[inv]

            # longitudinal slope = slope at the thalweg node
            is_thalweg = Q_nodes >= Q_row
            S_thal = np.full(n_rows, 1e-8)
            S_thal[inv[is_thalweg]] = S_nodes[is_thalweg]
            S_row = S_thal[inv]

            is_side = np.zeros(self.grid.number_of_nodes, dtype=bool)
            is_side[ditch[~is_thalweg]] = True

            R = ((self.n_t[ditch]*Q_row)/np.sqrt((6*S_row)/0.718))**(6/13)
            self.f_s[ditch] = (self._n_f_ditch/self.n_t[ditch])**(24/13)
            self.shear_stress[ditch] = self._rho_w*self._g*R*S_row*self.f_s[ditch]

            excess = np.maximum(self.shear_stress[ditch] - self._tau_c_ditch, 0.0)
            q_s = K_ditch * excess**2.457

            R_n = ((self._n_t_ditch*Q_nodes)/np.sqrt((6*S_nodes)/0.718))**(6/13)
            tau_n = self._rho_w*self._g*R_n*S_nodes*self.f_s[ditch]
            q_n = K_ditch * np.maximum(tau_n - self._tau_c_ditch, 0.0)**2.457
            

            W = np.minimum(np.sqrt((6/0.718)*R), 9*self.grid.dx)

            E[ditch] = np.where(is_thalweg, q_s * W, q_n * self.grid.dx)

        ## ======================================================
        ## Step 2: Calculate transport capacity and 
        ## shear stress for road surface
        ## ======================================================
        Mc = self._phi_c_a[road]*self._Sac[road]*(1-self._phi_f_a[road])*self._rho_s*self._area
        zed = np.clip(Maf[road] / Mc, 0.0, 1.0)

        self.n_t[road] = self._n_c + zed*(self._n_f - self._n_c) 

        y_d8 = ((self.n_t[road] * self._unit_discharge[road]) / np.sqrt(self._slope_safe[road])) ** (3/5)

        z_eff = z_init[road] + y_d8
        self._topographic_elev[road] = z_eff

        self._fa.run_one_step()
        self._df.map_depressions()
        Q_flood = self.grid.at_node['surface_water__discharge'].copy()
        q_flood = Q_flood/self.grid.dx

        S_flood = np.maximum(self.grid.at_node['topographic__steepest_slope'][road], slope_min[road])

        self._topographic_elev[road] = z_init[road]

        K_road = 10**(-4.348) / (self._d50**0.811)
        A_road = self._rho_w * self._g * S_flood**0.7 *\
            q_flood[road]**0.6 * self._n_f**1.5

        self.f_s[road] = (self._n_f / self.n_t[road]) ** 1.5
        self.shear_stress[road] = A_road * self.n_t[road]**(-0.9)

        excess_road  = np.maximum(self.shear_stress[road]  - self._tau_c, 0.0)

        E[road]  = K_road  * excess_road**2.457  * self.grid.dx
        
        stack_flip_ud = np.flipud(self._node_stack)
        for node_id in stack_flip_ud:
            rec = self._receiver_node[node_id]
            if (q_flood[node_id] > 0) and (rec != node_id):
                avail = max(Maf[node_id] / dt + sediment_influx[node_id], 0.0)
                if is_side:
                    # if is_side[node_id] > 0:
                        # pass through everything that arrives, plus own stock up to E
                    out = sediment_influx[node_id] + min(E[node_id], max(Maf[node_id] / dt, 0.0))
                else:
                    # road and thalweg: capacity-limited by what is available
                    out = min(E[node_id], avail)

                sediment_outflux[node_id] = out
                sediment_influx[rec] += out
            else:
                sediment_outflux[node_id] = 0

        return (sediment_influx-sediment_outflux, sediment_influx, sediment_outflux)

    ## ======================================================
    ## RK4 single step (fixed dt)
    ## ======================================================
    def rk4_step(self, Maf, dt):
        k1,s1,o1 = self.dmdt(Maf, dt)
        k2,s2,o2 = self.dmdt(Maf + 0.5*dt*k1, dt)
        k3,s3,o3 = self.dmdt(Maf + 0.5*dt*k2, dt)
        k4,s4,o4 = self.dmdt(Maf + dt*k3, dt)
        
        self.sediment_influx[:] = (1/6.0)*(s1 + 2.0*s2 + 2.0*s3 + s4)
        self.sediment_outflux[:] =(1/6.0)*(o1 + 2.0*o2 + 2.0*o3 + o4)

        return (Maf + (dt/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4))

    def run_one_step(self, dt):
        """Advance solution by time interval dt.
        """
        road = np.where(self._road_flag==1)[0]
        ditch = np.where(self._road_flag==0)[0]

        self._storm_dt = dt*86400
        self._Sa_init = self._Sa.copy()

        ## ======================================================
        ## ADAPTIVE INTEGRATION LOOP
        ## ======================================================
        dt_init = 5000 #sec
        
        t = 0
        self._step_dt = dt_init

        self._Q0 = self._discharge.copy()
        self._S0 = self._slope.copy()

        while t < self._storm_dt:
            self._step_dt = min(self._step_dt, self._storm_dt - t)
            t += self._step_dt

            self._Maf[:] = self.rk4_step(self._Maf, self._step_dt)

            self._Maf[self.grid.nodes[0,:]] -= self.sediment_influx[self.grid.nodes[0,:]]*self._step_dt
            self._Maf[self.grid.nodes[1:,0]] -= self.sediment_influx[self.grid.nodes[1:,0]]*self._step_dt
            self._Maf[self.grid.nodes[1:,-1]] -= self.sediment_influx[self.grid.nodes[1:,-1]]*self._step_dt

        Maf_crit = self._phi_c_a[road]*self._d95*(1-self._phi_f_a[road])*self._rho_s*self._area
                
        greater_than_Maf_crit = np.where(self._Maf[road] > Maf_crit)[0]
        less_than_Maf_crit = np.where(self._Maf[road] <= Maf_crit)[0]

        gt = road[greater_than_Maf_crit]
        lt = road[less_than_Maf_crit]

        self._Saf[lt] = self._Maf[lt]/\
            (self._phi_c_a[lt]*(1-self._phi_f_a[lt])*self._rho_s*self._area)
        self._Saf[gt] = (self._Maf[gt]/\
            ((1-self._phi_f_a[gt])*self._rho_s*self._area)\
            + self._d95*((1-self._phi_c_a[gt])/\
            (1-self._phi_f_a[gt])))*(1/(self._phi_c_a[gt] + 1))

        self._Saf[ditch] = self._Maf[ditch]/((1-self._phi_f_a[ditch])*self._rho_s*self._area)

        self._Sa[:] = np.maximum(self._Sac, self._Saf)
        
        self.Maf_plot.append(self._Maf[self.grid.nodes[self._row, 9:]]/self._Mac[self.grid.nodes[self._row, 9:]])
        self.t_plot.append(t)

        self._topographic_elev += (
            self._Sa - self._Sa_init
        )