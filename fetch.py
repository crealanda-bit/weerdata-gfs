# GFS (NOAA, via AWS) in hetzelfde formaat als de ECMWF-data.
import calendar, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import xarray as xr
import eccodes as ec
from ecmwf_basis import PARAMETERS, GEBIEDEN, gebied, int16, reken

SITE = os.environ.get("SITE", "")
VERSIE = 3
# alleen GFS levert zicht (in meters)
PARAMETERS = {**PARAMETERS,
              "zicht": ("Zicht", "m", 1, "gewoon", ["vis"], None)}
BASIS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
STAPPEN = list(range(0, 145, 3)) + list(range(150, 385, 6))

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
    ("vis", None): r":VIS:surface:",
    ("msl", None): r":PRMSL:mean sea level:",
    ("gh", 500): r":HGT:500 mb:",
    ("gh", 100): r":HGT:100 mb:",
    ("gh", 50): r":HGT:50 mb:",
}


# polair- en vortexkaart: heel rond, 90 t/m 10 graden N (om de 5), lengte om de 15
P_LAT = list(range(90, 9, -5))
P_LON = list(range(0, 360, 15))
P_VELDEN = [("msl", None), ("gh", 500), ("gh", 100), ("gh", 50)]


def schrijf_pool(velden, stappen):
    """velden: {(code, vlak, stap): raster}. Geeft de stappen die compleet zijn."""
    os.makedirs("site/pool", exist_ok=True)
    klaar = []
    for s in stappen:
        if all((c, v, s) in velden for c, v in P_VELDEN):
            delen = [velden[(c, v, s)] / (10 if c == "msl" else 1) for c, v in P_VELDEN]
            with open(f"site/pool/{s:03d}.bin", "wb") as f:
                f.write(b"".join(int16(d) for d in delen))
            klaar.append(s)
    return klaar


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


def vul_aan(oud, naam, stappen, klaar):
    """Stappen die nog niet binnen zijn komen uit de vorige run (van de eigen site)."""
    def tijd(r):
        return calendar.timegm(time.strptime(r[:13], "%Y-%m-%dT%H"))

    def haal(pad):
        url = f"{SITE}/{pad}?v={oud['binnen']}"
        return urllib.request.urlopen(url, timeout=30).read()

    verschil = (tijd(naam) - tijd(oud["run"])) // 3600
    runs = oud.get("runs") or [oud["run"]] * len(oud["stappen"])
    kandidaten = [(h - verschil, h, r) for h, r in zip(oud["stappen"], runs)
                  if h - verschil > stappen[-1]]

    def paden(h):
        return [f"{h:03d}.bin"] + [f"d/{g}/{p}/{h:03d}.bin"
                                   for g in GEBIEDEN for p in klaar]

    def download(k):
        try:
            return k, [haal(p) for p in paden(k[1])]
        except Exception:
            return k, None

    alle, alle_runs, vorige = list(stappen), [naam] * len(stappen), stappen[-1]
    with ThreadPoolExecutor(8) as pool:
        for (nieuw, was, r), inhoud in pool.map(download, kandidaten):
            if inhoud is None:
                continue
            i = oud["stappen"].index(was)
            oude_duur = was - oud["stappen"][i - 1] if i else nieuw - vorige
            for pad, data in zip(paden(nieuw), inhoud):
                if "/neerslag/" in pad or "/sneeuw/" in pad:
                    # hoeveelheid aanpassen aan de lengte van de tijdstap
                    w = np.frombuffer(data, "<i2").astype("float32")
                    w[w == -32768] = np.nan
                    data = int16(w * (nieuw - vorige) / oude_duur)
                os.makedirs(os.path.dirname("site/" + pad), exist_ok=True)
                with open("site/" + pad, "wb") as f:
                    f.write(data)
            alle.append(nieuw)
            alle_runs.append(r)
            vorige = nieuw
    return alle, alle_runs


def bestaat(t, s):
    try:
        urllib.request.urlopen(pad(t, s) + ".idx", timeout=30).close()
        return True
    except Exception:
        return False


def nieuwste():
    """Nieuwste run en de stappen die daarvan al online staan."""
    nu = int(time.time()) // 21600 * 21600
    for t in range(nu, nu - 5 * 21600, -21600):
        if not bestaat(t, 6):
            continue
        laag, hoog = STAPPEN.index(6), len(STAPPEN) - 1
        while laag < hoog:
            mid = (laag + hoog + 1) // 2
            if bestaat(t, STAPPEN[mid]):
                laag = mid
            else:
                hoog = mid - 1
        return t, STAPPEN[:laag + 1]
    raise SystemExit("Geen GFS-run gevonden")


def stap(t, s):
    url = pad(t, s)
    regels = get(url + ".idx").decode().splitlines()
    begin = [int(r.split(":")[1]) for r in regels]
    uit = {}
    wil = s % 12 == 0 and s <= 240
    for sleutel, patroon in VELDEN.items():
        if sleutel in P_VELDEN[2:] and not wil:
            continue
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
        if wil and sleutel in P_VELDEN:
            uit[sleutel + (s,)] = da.sel(latitude=P_LAT, longitude=P_LON,
                                         method="nearest").values
    print("stap", s, flush=True)
    return uit


def main():
    t, stappen = nieuwste()
    naam = time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(t))
    eerste, vorig = None, None
    try:
        oud = json.load(urllib.request.urlopen(f"{SITE}/index.json?t={int(time.time())}", timeout=20))
        if oud.get("versie") == VERSIE:
            vorig = oud
        if oud["run"] == naam:
            eerste = oud.get("eerste", oud.get("binnen"))
        if (oud["run"] == naam and oud.get("nieuw", len(oud["stappen"])) >= len(stappen)
                and oud.get("versie") == VERSIE):
            print("Geen nieuwe run:", naam)
            return False
    except Exception as e:
        print("Nog geen eerdere gegevens:", e)

    def probeer(s):
        try:
            return stap(t, s)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            print("stap", s, "staat nog niet online", flush=True)
            return None

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(probeer, stappen))
    if None in data:  # alleen de aaneengesloten stappen vanaf het begin
        n = data.index(None)
        data, stappen = data[:n], stappen[:n]
        if n < 3:
            print("Nog te weinig stappen, volgende keer opnieuw:", naam)
            return False
    vorm = {n: data[1][("2t", None)][n] for n in GEBIEDEN}

    def reeks(sleutel, g):
        leeg = np.full(vorm[g].shape, np.nan, "float32")
        w = np.stack([d[sleutel][g].values if sleutel in d else leeg for d in data])
        if sleutel[0] == "tp":
            w[0] = 0  # op stap 0 is er nog geen neerslag
        return w

    def schrijf(map_, i, inhoud):
        os.makedirs(map_, exist_ok=True)
        with open(f"{map_}/{stappen[i]:03d}.bin", "wb") as f:
            f.write(inhoud)

    msl, gh = reeks(("msl", None), "groot"), reeks(("gh", 500), "groot")
    if np.isnan(msl).any() or np.isnan(gh).any():
        raise SystemExit("drukkaart is niet compleet")
    for i in range(len(stappen)):
        schrijf("site", i, int16(msl[i] / 10) + int16(gh[i]))

    klaar = {}
    for p, (titel, eenheid, schaal, soort, codes, vlak) in PARAMETERS.items():
        if not all((c, vlak) in data[1] for c in codes):
            print("Overgeslagen:", p)
            continue
        for g in GEBIEDEN:
            w = reken(soort, [reeks((c, vlak), g) for c in codes],
                      "%" if soort == "procent" else "")
            for i in range(len(stappen)):
                schrijf(f"site/d/{g}/{p}", i, int16(w[i] * schaal))
        klaar[p] = dict(titel=titel, eenheid=eenheid, schaal=schaal)

    def raster(da):
        return dict(lat=[float(x) for x in da.latitude.values[[0, -1]]],
                    lon=[float(x) for x in da.longitude.values[[0, -1]]],
                    ny=da.sizes["latitude"], nx=da.sizes["longitude"])

    gebieden = {g: raster(vorm[g]) for g in GEBIEDEN}
    alle_stappen, runs = list(stappen), [naam] * len(stappen)
    if vorig:
        alle_stappen, runs = vul_aan(vorig, naam, stappen, klaar)
    binnen = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    info = dict(run=naam, binnen=binnen, eerste=eerste or binnen,
                versie=VERSIE, stappen=alle_stappen, runs=runs, nieuw=len(stappen), **gebieden["groot"],
                gebieden=gebieden, parameters=klaar)
    velden = {k: v for d in data for k, v in d.items() if len(k) == 3}
    wil = [s for s in stappen if s % 12 == 0 and s <= 240]
    info["pool"] = dict(stappen=schrijf_pool(velden, wil))
    with open("site/index.json", "w") as f:
        json.dump(info, f, ensure_ascii=False)
    print("Klaar:", naam, len(klaar), "parameters")
    return True


if __name__ == "__main__":
    nieuw = main()
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.write(f"nieuw={'ja' if nieuw else 'nee'}\n")
