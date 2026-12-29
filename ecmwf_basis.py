# Haalt de nieuwste ECMWF-run op en maakt kleine bestandjes voor de kaarten.
#
# site/000.bin ...               drukkaart (zelfde formaat als voorheen)
# site/d/<gebied>/<naam>/000.bin een parameter per tijdstap (Int16)
# site/index.json                run, tijdstappen, gebieden en parameters
#
# Waarde in de browser = getal / schaal. -32768 betekent: geen waarde.
import json, os, time, urllib.request
import numpy as np

SITE = os.environ.get("SITE", "")
VERSIE = 3          # verhoog dit als je parameters wijzigt: dan bouwt hij opnieuw
LEEG = -32768

# naam: (noord, zuid, west, oost, om de hoeveel punten van 0,25 graad)
GEBIEDEN = {
    "groot":   (80, 20, -80, 40, 4),   # om de 1 graad
    "benelux": (55, 48,   1, 10, 1),   # volle 0,25 graad
}

# Nieuwe parameter = een regel erbij.
# naam: (titel, eenheid, schaal, soort, ECMWF-codes, drukvlak)
PARAMETERS = {
    "temperatuur":  ("Temperatuur",            "°C",   10, "temp",    ["2t"],         None),
    "dauwpunt":     ("Dauwpunt",               "°C",   10, "temp",    ["2d"],         None),
    "neerslag":     ("Neerslag per tijdstap",  "mm",   10, "som",     ["tp"],         None),
    "sneeuw":       ("Sneeuw (water) per tijdstap", "mm", 10, "som",  ["sf"],         None),
    "wind":         ("Wind",                   "km/u", 10, "wind",    ["10u", "10v"], None),
    "windrichting": ("Windrichting",           "°",     1, "richting",["10u", "10v"], None),
    "windstoten":   ("Windstoten",             "km/u", 10, "stoten",  ["10fg"],       None),
    "bewolking":    ("Bewolking",              "%",     1, "procent", ["tcc"],        None),
    "onweer":       ("Onweersenergie (CAPE)",  "J/kg",  1, "gewoon",  ["mucape"],     None),
    "vocht":        ("Vocht in de lucht",      "mm",   10, "gewoon",  ["tcwv"],       None),
    "temp850":      ("Temperatuur op 1,5 km",  "°C",   10, "temp",    ["t"],          850),
    "straalstroom": ("Straalstroom",           "km/u", 10, "wind",    ["u", "v"],     300),
}

BRONNEN = ("google", "azure", "ecmwf", "aws")


def gebied(da, naam):
    noord, zuid, west, oost, om = GEBIEDEN[naam]
    da = da.assign_coords(longitude=((da.longitude + 180) % 360) - 180).sortby("longitude")
    da = da.sel(latitude=slice(noord, zuid), longitude=slice(west, oost))
    return da.isel(latitude=slice(0, None, om), longitude=slice(0, None, om))


def int16(waarden):
    w = np.where(np.isfinite(waarden), np.round(waarden), LEEG)
    return np.clip(w, LEEG, 32767).astype("<i2").tobytes()


def lees(c, basis, stappen, code, vlak):
    """Downloadt een parameter en geeft {gebied: DataArray} terug.

    ECMWF kan een parameter over meerdere namen verdelen (windstoten: 10fg3
    en 10fg). Daarom voegen we alle stukken samen op tijdstap. Een tijdstap
    die ontbreekt blijft leeg.
    """
    import cfgrib
    import xarray as xr
    doel = f"{code}{vlak or ''}.grib2"
    extra = dict(levtype="pl", levelist=vlak) if vlak else {}
    c.retrieve(**basis, step=stappen, param=code, target=doel, **extra)

    uit, gevonden, eenheid = {}, set(), ""
    for ds in cfgrib.open_datasets(doel, backend_kwargs={"indexpath": ""}):
        for var in ds.data_vars:
            da = ds[var]
            if "step" not in da.dims:
                da = da.expand_dims("step")
            uren = np.atleast_1d(da.step.values) / np.timedelta64(1, "h")
            eenheid = da.attrs.get("GRIB_units", eenheid)
            for g in GEBIEDEN:
                deel = gebied(da, g).transpose("step", "latitude", "longitude")
                waarden = deel.values
                if g not in uit:
                    uit[g] = xr.DataArray(
                        np.full((len(stappen),) + waarden.shape[1:], np.nan, "float32"),
                        dims=("step", "latitude", "longitude"),
                        coords=dict(latitude=deel.latitude.values,
                                    longitude=deel.longitude.values))
                for j, uur in enumerate(uren):
                    s = int(round(float(uur)))
                    if s in stappen:
                        uit[g].values[stappen.index(s)] = waarden[j]
                        gevonden.add(s)
        ds.close()
    os.remove(doel)   # schijfruimte vrijhouden

    if not gevonden:
        raise ValueError(f"{code}: geen gegevens gevonden")
    mist = [s for s in stappen if s not in gevonden]
    if mist:
        print(f"Let op: {code} mist {len(mist)} tijdstappen:", mist, flush=True)
    for da in uit.values():
        da.attrs["GRIB_units"] = eenheid
    return uit


def reken(soort, velden, eenheid_bron):
    """Van ruwe ECMWF-waarden (tijd, breedte, lengte) naar leesbare eenheden."""
    a = velden[0]
    if soort == "temp":
        return a - 273.15
    if soort == "wind":
        return np.hypot(a, velden[1]) * 3.6
    if soort == "richting":   # waar de wind vandaan komt
        return (270 - np.degrees(np.arctan2(velden[1], a))) % 360
    if soort == "stoten":
        return a * 3.6
    if soort == "procent":
        return a * 100 if eenheid_bron != "%" else a
    if soort == "som":        # ECMWF telt op vanaf de start van de run
        if eenheid_bron == "m":
            a = a * 1000
        return np.maximum(np.diff(a, axis=0, prepend=a[:1]), 0)
    return a


def main():
    """Probeert de bronnen om de beurt, zodat een storing bij een ervan niet ophoudt."""
    from ecmwf.opendata import Client
    for bron in BRONNEN:
        try:
            print("Bron:", bron, flush=True)
            return haal(Client(source=bron, maximum_retries=3, retry_after=15))
        except Exception as e:
            print("Mislukt bij", bron, "-", e, flush=True)
    raise SystemExit("Geen enkele bron werkte")


def haal(c):
    # nieuwste run waarvan ook de laatste stap er al is
    run = c.latest(type="fc", step=144, param="msl")
    naam = run.strftime("%Y-%m-%dT%H:00Z")
    stappen = list(range(0, 145, 3))
    if run.hour in (0, 12) and c.latest(type="fc", step=240, param="msl") == run:
        stappen += list(range(150, 241, 6))

    try:
        url = f"{SITE}/index.json?t={int(time.time())}"
        oud = json.load(urllib.request.urlopen(url, timeout=20))
        if (oud["run"] == naam and len(oud["stappen"]) >= len(stappen)
                and oud.get("versie") == VERSIE):
            print("Geen nieuwe run:", naam)
            return False
    except Exception as e:
        print("Nog geen eerdere gegevens:", e)

    basis = dict(date=run.strftime("%Y%m%d"), time=run.hour, type="fc")
    os.makedirs("site", exist_ok=True)

    # 1. drukkaart, zoals voorheen (mislukt dit, dan de volgende bron)
    msl = lees(c, basis, stappen, "msl", None)["groot"]
    gh = lees(c, basis, stappen, "gh", 500)["groot"]
    if np.isnan(msl.values).any() or np.isnan(gh.values).any():
        raise ValueError("drukkaart is niet compleet")
    for i, s in enumerate(stappen):
        with open(f"site/{s:03d}.bin", "wb") as f:
            f.write(int16(msl.values[i] / 10) + int16(gh.values[i]))

    # 2. alle andere parameters
    klaar, cache = {}, {}
    for p, (titel, eenheid, schaal, soort, codes, vlak) in PARAMETERS.items():
        try:
            # windstoten bestaan niet op tijdstap 0
            vraag = stappen[1:] if soort == "stoten" else stappen
            for code in codes:
                if (code, vlak) not in cache:
                    cache[(code, vlak)] = lees(c, basis, vraag, code, vlak)
            for g in GEBIEDEN:
                das = [cache[(code, vlak)][g] for code in codes]
                w = reken(soort, [d.values for d in das],
                          das[0].attrs.get("GRIB_units", ""))
                if len(w) < len(stappen):
                    w = np.concatenate([np.full((1,) + w.shape[1:], np.nan), w])
                os.makedirs(f"site/d/{g}/{p}", exist_ok=True)
                for i, s in enumerate(stappen):
                    with open(f"site/d/{g}/{p}/{s:03d}.bin", "wb") as f:
                        f.write(int16(w[i] * schaal))
            klaar[p] = dict(titel=titel, eenheid=eenheid, schaal=schaal)
            print("Gelukt:", p, flush=True)
        except Exception as e:
            print("Overgeslagen:", p, "-", e, flush=True)

    def raster(da):
        return dict(lat=[float(x) for x in da.latitude.values[[0, -1]]],
                    lon=[float(x) for x in da.longitude.values[[0, -1]]],
                    ny=da.sizes["latitude"], nx=da.sizes["longitude"])

    # een willekeurig veld is genoeg om het Benelux-raster te beschrijven
    gebieden = {"groot": raster(msl)}
    if cache:
        gebieden["benelux"] = raster(next(iter(cache.values()))["benelux"])

    binnen = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    info = dict(run=naam, binnen=binnen, versie=VERSIE, stappen=stappen,
                **gebieden["groot"], gebieden=gebieden, parameters=klaar)
    with open("site/index.json", "w") as f:
        json.dump(info, f, ensure_ascii=False)
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(f'<meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                f"<h2>ECMWF</h2><p>Run: {naam}<br>Binnen: {binnen} (UTC)<br>"
                f"Parameters: {', '.join(klaar)}</p>")
    print("Klaar:", naam, len(stappen), "stappen,", len(klaar), "parameters")
    return True


if __name__ == "__main__":
    nieuw = main()
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.write(f"nieuw={'ja' if nieuw else 'nee'}\n")
