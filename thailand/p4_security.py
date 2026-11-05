"""
P4 (operational security): security constraints for the Thai synchronous area, added to the regional model through
PyPSA-Earth's extra_functionality (used by thailand/solve_regional.py, scenarios P4_*).

The Thai synchronous area is Thailand plus the contracted Lao plants and Hongsa, which feed the Thai grid through AC
lines. For every hour t:

- Linear relaxation of unit commitment for the synchronous plants s (thermal generators, run-of-river, reservoir and
  pumped hydro): online capacity u[s,t] >= 0 with  min_stable[s] * u <= p <= u <= p_max_pu * p_nom  (p_nom a variable
  for extendable plants). Keeping units online above their output is what costs fuel.
- (I) minimum inertia:  sum_s H[s] * u[s,t] + H_gfm * P_gfm >= E_min  (MWs, H on the MW base).
- (R) upward reserve:  sum_s r[s,t] + sum_b r[b,t] >= R_t, with r[s,t] <= u[s,t] - p[s,t] and, for battery
  dischargers b, r[b,t] <= P_b - p[b,t]; R_t = contingency + a * load_t + b * wind_t + c * solar_t.
- (S) SNSP limit:  VRE + battery discharge + DC imports <= limit * (load + battery charging + electrolysis + net
  exports over the AC ties). DC imports (Malaysian link) count as non-synchronous; DC exports get no credit in the
  denominator, which is stricter than EirGrid's definition but keeps the LP convex. Net AC flows are signed, so AC
  imports reduce the denominator (also conservative).
- (G) grid-forming batteries: the Thai battery dischargers contribute H_gfm x rated power to inertia and their output
  does not count as non-synchronous; their investment cost (charger link and store) rises by gfm_cost_premium.

Parameter values and their sources: papers/P4_Operational_Security/LITERATURE.md and PLAN.md section 4.
"""

import numpy as np
import pandas as pd
import xarray as xr

VRE = ["solar", "onwind", "offwind-ac", "offwind-dc"]


def da(values, dim, labels):
    return xr.DataArray(np.asarray(values, dtype=float), coords={dim: list(labels)}, dims=[dim])


def thai_area(n):
    th = n.buses.index[n.buses.index.str.startswith("TH")]
    ipp = n.links[n.links.carrier == "Lao IPP export"]
    return th, th.union(pd.Index(ipp.bus0.unique()))


def add_security(n, pe, H, min_stable, E_min=None, reserve=None, snsp=None, gfm=None):
    """Wrap pe.extra_functionality with the constraints above. reserve = dict(contingency, load, wind, solar);
    gfm = dict(H, cost_premium). Returns a short description for the log."""
    th, area = thai_area(n)
    g, su, lk = n.generators, n.storage_units, n.links
    sync_g = g.index[g.bus.isin(area) & g.carrier.isin(H)]
    sync_s = su.index[su.bus.isin(area) & su.carrier.isin(H)]
    dis = lk.index[(lk.carrier == "battery discharger") & lk.bus1.isin(th)]
    chg = lk.index[(lk.carrier == "battery charger") & lk.bus0.isin(th)]
    h2 = lk.index[(lk.carrier == "H2 electrolysis") & lk.bus0.isin(th)]
    vre = g.index[g.bus.isin(th) & g.carrier.isin(VRE)]
    loads = n.loads.index[n.loads.bus.isin(th)]
    ties = lk[lk.carrier.isin(["cross-border AC", "DC"]) & (lk.bus0.isin(th) ^ lk.bus1.isin(th))]
    out_sign = pd.Series(np.where(ties.bus0.isin(th), 1.0, -1.0), index=ties.index)  # +1: p0 > 0 is an export
    if gfm:
        # Wogrin et al. (2020), Table 4: grid-forming BESS 3.4 vs 3.2 M EUR/GW/yr, i.e. the whole battery investment is
        # 6.25% higher. In PyPSA-Earth the inverter cost sits on the charger link and the energy cost on the store (the
        # discharger has zero capital cost), so the premium is applied to both Thai chargers and Thai battery stores.
        lk.loc[chg, "capital_cost"] *= 1 + gfm["cost_premium"]
        st = n.stores.index[(n.stores.carrier == "battery") & n.stores.bus.str.startswith("TH")]
        n.stores.loc[st, "capital_cost"] *= 1 + gfm["cost_premium"]
    pmax_g = n.get_switchable_as_dense("Generator", "p_max_pu")[sync_g]
    pmax_s = n.get_switchable_as_dense("StorageUnit", "p_max_pu")[sync_s]
    original = pe.extra_functionality

    def extra(n, snapshots):
        original(n, snapshots)
        m = n.model
        sn = pd.Index(snapshots, name="snapshot")
        # online capacity (relaxed commitment)
        ug = m.add_variables(lower=0, coords=[sn, pd.Index(sync_g, name="Generator-sync")], name="Generator-online")
        us = m.add_variables(lower=0, coords=[sn, pd.Index(sync_s, name="StorageUnit-sync")], name="StorageUnit-online")
        pg = m["Generator-p"].sel(Generator=list(sync_g)).rename(Generator="Generator-sync")
        ps = m["StorageUnit-p_dispatch"].sel(StorageUnit=list(sync_s)).rename(StorageUnit="StorageUnit-sync")
        ms_g = da(g.carrier[sync_g].map(min_stable).values, "Generator-sync", sync_g)
        ms_s = da(su.carrier[sync_s].map(min_stable).values, "StorageUnit-sync", sync_s)
        m.add_constraints(pg - ug <= 0, name="sync-g-p-le-online")
        m.add_constraints(ps - us <= 0, name="sync-s-p-le-online")
        m.add_constraints(pg - ms_g * ug >= 0, name="sync-g-min-stable")
        m.add_constraints(ps - ms_s * us >= 0, name="sync-s-min-stable")
        ext = sync_g[g.p_nom_extendable[sync_g]]
        fix = sync_g[~g.p_nom_extendable[sync_g]]
        if len(fix):
            cap = xr.DataArray((pmax_g[fix] * g.p_nom[fix]).loc[snapshots].values, coords=[sn, pd.Index(fix, name="Generator-sync")])
            m.add_constraints(ug.sel({"Generator-sync": list(fix)}) <= cap, name="sync-g-online-le-cap-fixed")
        if len(ext):
            pn = m["Generator-p_nom"].sel({"Generator-ext": list(ext)}).rename({"Generator-ext": "Generator-sync"})
            pu = xr.DataArray(pmax_g[ext].loc[snapshots].values, coords=[sn, pd.Index(ext, name="Generator-sync")])
            m.add_constraints(ug.sel({"Generator-sync": list(ext)}) - pu * pn <= 0, name="sync-g-online-le-cap-ext")
        caps = xr.DataArray((pmax_s * su.p_nom[sync_s]).loc[snapshots].values, coords=[sn, pd.Index(sync_s, name="StorageUnit-sync")])
        m.add_constraints(us <= caps, name="sync-s-online-le-cap")

        if E_min is not None:
            hg = da(g.carrier[sync_g].map(H).values, "Generator-sync", sync_g)
            hs = da(su.carrier[sync_s].map(H).values, "StorageUnit-sync", sync_s)
            lhs = (hg * ug).sum("Generator-sync") + (hs * us).sum("StorageUnit-sync")
            if gfm:
                ext_d = [i for i in dis if lk.p_nom_extendable[i]]
                fix_d = [i for i in dis if not lk.p_nom_extendable[i]]
                if ext_d:
                    lhs = lhs + gfm["H"] * m["Link-p_nom"].sel({"Link-ext": ext_d}).sum()
                E = E_min - gfm["H"] * lk.p_nom[fix_d].sum()
            else:
                E = E_min
            m.add_constraints(lhs >= E, name="TH-min-inertia")

        if reserve is not None:
            rg = m.add_variables(lower=0, coords=[sn, pd.Index(sync_g, name="Generator-sync")], name="Generator-reserve")
            rs = m.add_variables(lower=0, coords=[sn, pd.Index(sync_s, name="StorageUnit-sync")], name="StorageUnit-reserve")
            m.add_constraints(rg + pg - ug <= 0, name="reserve-g-headroom")
            m.add_constraints(rs + ps - us <= 0, name="reserve-s-headroom")
            total = rg.sum("Generator-sync") + rs.sum("StorageUnit-sync")
            if len(dis):
                rb = m.add_variables(lower=0, coords=[sn, pd.Index(dis, name="Link-bat")], name="Link-battery-reserve")
                pb = m["Link-p"].sel(Link=list(dis)).rename(Link="Link-bat")
                ext_d = [i for i in dis if lk.p_nom_extendable[i]]
                fix_d = [i for i in dis if not lk.p_nom_extendable[i]]
                if ext_d:
                    pn = m["Link-p_nom"].sel({"Link-ext": ext_d}).rename({"Link-ext": "Link-bat"})
                    m.add_constraints(rb.sel({"Link-bat": ext_d}) + pb.sel({"Link-bat": ext_d}) - pn <= 0, name="reserve-bat-ext")
                if fix_d:
                    cap = da(lk.p_nom[fix_d].values, "Link-bat", fix_d)
                    m.add_constraints(rb.sel({"Link-bat": fix_d}) + pb.sel({"Link-bat": fix_d}) <= cap, name="reserve-bat-fix")
                total = total + rb.sum("Link-bat")
            load = n.loads_t.p_set[loads].sum(axis=1).loc[snapshots]
            req = reserve["contingency"] + reserve["load"] * load
            rhs = xr.DataArray(req.values, coords=[sn])
            lhs = total
            p = m["Generator-p"]
            for car, share in [("onwind", reserve["wind"]), ("solar", reserve["solar"])]:
                i = [x for x in vre if g.carrier[x] == car]
                if share and i:
                    lhs = lhs - share * p.sel(Generator=i).sum("Generator")
            m.add_constraints(lhs >= rhs, name="TH-reserve")

        if snsp is not None:
            p, lp = m["Generator-p"], m["Link-p"]
            dis_ns = [] if gfm else list(dis)
            num = p.sel(Generator=list(vre)).sum("Generator")
            if dis_ns:
                num = num + (lk.efficiency[dis_ns].mean()) * lp.sel(Link=dis_ns).sum("Link")
            dc = [i for i in ties.index if ties.carrier[i] == "DC"]
            ac = [i for i in ties.index if ties.carrier[i] == "cross-border AC"]
            if dc:  # DC imports count as non-synchronous; DC exports get no credit (conservative, keeps the LP convex)
                imp = m.add_variables(lower=0, coords=[sn], name="TH_DC_import")
                m.add_constraints(imp + (da(out_sign[dc].values, "Link", dc) * lp.sel(Link=dc)).sum("Link") >= 0, name="TH-DC-import-def")
                num = num + imp
            den_var = lp.sel(Link=list(chg) + list(h2)).sum("Link") if len(chg) + len(h2) else 0
            if ac:
                den_var = den_var + (da(out_sign[ac].values, "Link", ac) * lp.sel(Link=ac)).sum("Link")
            load = xr.DataArray(n.loads_t.p_set[loads].sum(axis=1).loc[snapshots].values, coords=[sn])
            m.add_constraints(num - snsp * den_var <= snsp * load, name="TH-SNSP")

    pe.extra_functionality = extra
    return {"sync generators": len(sync_g), "sync storage": len(sync_s), "batteries": len(dis), "ties": len(ties),
            "E_min_MWs": E_min, "reserve": reserve, "snsp": snsp, "gfm": gfm}
