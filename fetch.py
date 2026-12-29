# GFS (NOAA, via AWS) in hetzelfde formaat als de ECMWF-data.
import json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import xarray as xr
import eccodes as ec
from ecmwf_basis import PARAMETERS, GEBIEDEN, gebied, int16, reken

SITE = os.environ.get("SITE", "")
VERSIE = 1
BASIS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
STAPPEN = list(range(0, 145, 3)) + list(range(150, 241, 6))

# (ECMWF-code, drukvlak): zoekpatroon in het .idx-bestand van GFS
VELDEN = {
    ("2t", None): r":TMP:2 m above ground:",
    ("2d", None): r":DPT:2 m above ground:",
    ("tp", None): r":APCP:surface:0-\d+ (hour|day) acc",
    ("10u", None): r":UGRD:10 m above ground:",
    ("10v", None): r":VGRD:10 m above ground:",
    ("10fg", None): r":GUST:surface:",
    ("tcc", None): r":TCDC:entire atmosphere:(?!.* ave )",
    ("mucape", None): r":CAPE:surface:",
    ("tcwv", None): r":PWAT:entire atmosphere",
    ("t", 850): r":TMP:850 mb:",
    ("u", 300): r":UGRD:300 mb:",
    ("v", 300): r":VGRD:300 mb:",
    ("msl", None): r":PRMSL:mean sea level:",
    ("gh", 500): r":HGT:500 mb:",
}


def get(url, bereik=None):
    for poging in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": bereik} if bereik else {})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            if poging == 3:
                raise
            time.sleep(5 * (poging + 1))


def pad(t, s):
    d, u = time.strftime("%Y%m%d %H", time.gmtime(t)).split()
    return f"{BASIS}/gfs.{d}/{u}/atmos/gfs.t{u}z.pgrb2.0p25.f{s:03d}"


def nieuwste():
    """Nieuwste run waarvan ook de laatste stap er al is."""
    nu = int(time.time()) // 21600 * 21600
    for t in range(nu, nu - 5 * 21600, -21600):
        try:
            urllib.request.urlopen(pad(t, STAPPEN[-1]) + ".idx", timeout=30)
            return t
        except Exception:
            pass
    raise SystemExit("Geen complete GFS-run gevonden")


def stap(t, s):
    url = pad(t, s)
    regels = get(url + ".idx").decode().splitlines()
    begin = [int(r.split(":")[1]) for r in regels]
    uit = {}
    for sleutel, patroon in VELDEN.items():
        i = next((i for i, r in enumerate(regels) if re.search(patroon, r)), None)
        if i is None:
            continue
        eind = begin[i + 1] - 1 if i + 1 < len(begin) else ""
        g = ec.codes_new_from_message(get(url, f"bytes={begin[i]}-{eind}"))
        nx, ny = ec.codes_get(g, "Ni"), ec.codes_get(g, "Nj")
        da = xr.DataArray(
            ec.codes_get_values(g).reshape(ny, nx).astype("float32"),
            dims=("latitude", "longitude"),
            coords=dict(latitude=np.linspace(90, -90, ny),
                        longitude=np.arange(nx) * 360 / nx))
        ec.codes_release(g)
        uit[sleutel] = {n: gebied(da, n).load() for n in GEBIEDEN}
    print("stap", s, flush=True)
    return uit


def main():
    t = nieuwste()
    naam = time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(t))
    try:
        oud = json.load(urllib.request.urlopen(f"{SITE}/index.json?t={int(time.time())}", timeout=20))
        if oud["run"] == naam and oud.get("versie") == VERSIE:
            print("Geen nieuwe run:", naam)
            return False
    except Exception as e:
        print("Nog geen eerdere gegevens:", e)

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(lambda s: stap(t, s), STAPPEN))
    vorm = {n: data[1][("2t", None)][n] for n in GEBIEDEN}

    def reeks(sleutel, g):
        leeg = np.full(vorm[g].shape, np.nan, "float32")
        w = np.stack([d[sleutel][g].values if sleutel in d else leeg for d in data])
        if sleutel[0] == "tp":
            w[0] = 0  # op stap 0 is er nog geen neerslag
        return w

    def schrijf(map_, i, inhoud):
        os.makedirs(map_, exist_ok=True)
        with open(f"{map_}/{STAPPEN[i]:03d}.bin", "wb") as f:
            f.write(inhoud)

    msl, gh = reeks(("msl", None), "groot"), reeks(("gh", 500), "groot")
    if np.isnan(msl).any() or np.isnan(gh).any():
        raise SystemExit("drukkaart is niet compleet")
    for i in range(len(STAPPEN)):
        schrijf("site", i, int16(msl[i] / 10) + int16(gh[i]))

    klaar = {}
    for p, (titel, eenheid, schaal, soort, codes, vlak) in PARAMETERS.items():
        if not all((c, vlak) in data[1] for c in codes):
            print("Overgeslagen:", p)
            continue
        for g in GEBIEDEN:
            w = reken(soort, [reeks((c, vlak), g) for c in codes],
                      "%" if soort == "procent" else "")
            for i in range(len(STAPPEN)):
                schrijf(f"site/d/{g}/{p}", i, int16(w[i] * schaal))
        klaar[p] = dict(titel=titel, eenheid=eenheid, schaal=schaal)

    def raster(da):
        return dict(lat=[float(x) for x in da.latitude.values[[0, -1]]],
                    lon=[float(x) for x in da.longitude.values[[0, -1]]],
                    ny=da.sizes["latitude"], nx=da.sizes["longitude"])

    gebieden = {g: raster(vorm[g]) for g in GEBIEDEN}
    info = dict(run=naam, binnen=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
                versie=VERSIE, stappen=STAPPEN, **gebieden["groot"],
                gebieden=gebieden, parameters=klaar)
    with open("site/index.json", "w") as f:
        json.dump(info, f, ensure_ascii=False)
    print("Klaar:", naam, len(klaar), "parameters")
    return True


if __name__ == "__main__":
    nieuw = main()
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.write(f"nieuw={'ja' if nieuw else 'nee'}\n")
