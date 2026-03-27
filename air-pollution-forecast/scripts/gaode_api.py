# gaode_api.py
import json
import os
import time
import pandas as pd
import requests


def load_amap_key():
    # priority: env -> config file
    key = os.environ.get("AMAP_API_KEY")
    if key:
        return key

    cfg_path = os.path.join(os.path.dirname(__file__), "..", "assets", "config", "api_keys.json")
    cfg_path = os.path.abspath(cfg_path)
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        key = data.get("AMAP_API_KEY")
        if key:
            return key

    raise RuntimeError(
        "AMAP_API_KEY not set. Provide env AMAP_API_KEY or assets/config/api_keys.json"
    )


def get_location_info(lat, lon):
    """
    Use AMap reverse-geocoding to get city info.
    """
    api_key = load_amap_key()
    url = "https://restapi.amap.com/v3/geocode/regeo"
    params = {
        "key": api_key,
        "location": f"{lon},{lat}",
        "output": "json",
        "extensions": "base",
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if data.get("status") == "1" and data.get("info") == "OK":
            address_component = data["regeocode"]["addressComponent"]
            city = address_component.get("city", "")
            district = address_component.get("district", "")
            township = address_component.get("township", "")
            formatted_address = data["regeocode"].get("formatted_address", "")

            return {
                "city": city,
                "district": district,
                "township": township,
                "formatted_address": formatted_address,
            }
        return None
    except Exception:
        return None


def filter_by_city(df: pd.DataFrame, city_name: str, sleep_s: float = 0.2):
    """
    Filter station rows by querying AMap reverse-geocoding.
    Requires lat/lon columns in df.
    """
    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("Missing lat/lon in dataframe")

    keep_rows = []
    for _, row in df.iterrows():
        info = get_location_info(row["lat"], row["lon"])
        if info and city_name in info.get("formatted_address", ""):
            keep_rows.append(row)
        time.sleep(sleep_s)

    return pd.DataFrame(keep_rows)


if __name__ == "__main__":
    print("This script provides AMap-based filtering. Configure AMAP_API_KEY first.")
