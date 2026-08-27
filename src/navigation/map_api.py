import requests
from typing import Optional, Dict, Any, List

class MapAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://restapi.amap.com/v3"
    
    def geocode(self, address: str) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/geocode/geo"
        params = {
            "address": address,
            "key": self.api_key
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            result = response.json()
            if result["status"] == "1":
                geocodes = result["geocodes"][0]
                location = geocodes["location"].split(",")
                return {
                    "formatted_address": geocodes["formatted_address"],
                    "province": geocodes["province"],
                    "city": geocodes["city"],
                    "district": geocodes["district"],
                    "location": geocodes["location"],
                    "lat": float(location[1]),
                    "lng": float(location[0])
                }
            else:
                return None
        except Exception as e:
            print(f"Geocode error: {e}")
            return None
    
    def reverse_geocode(self, location: str) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/geocode/regeo"
        params = {
            "location": location,
            "key": self.api_key
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            result = response.json()
            if result["status"] == "1":
                regeocode = result["regeocode"]
                return {
                    "formatted_address": regeocode["formatted_address"],
                    "address_component": regeocode["addressComponent"]
                }
            else:
                return None
        except Exception as e:
            print(f"Reverse geocode error: {e}")
            return None
    
    def search_poi(self, keywords: str, city: str = "") -> Optional[List[Dict[str, Any]]]:
        url = f"{self.base_url}/place/text"
        params = {
            "keywords": keywords,
            "city": city,
            "key": self.api_key
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            result = response.json()
            if result["status"] == "1":
                return result["pois"]
            else:
                return None
        except Exception as e:
            print(f"POI search error: {e}")
            return None
    
    def driving_route(self, origin: str, destination: str) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/direction/driving"
        params = {
            "origin": origin,
            "destination": destination,
            "key": self.api_key,
            "strategy": 0
        }
        try:
            response = requests.get(url, params=params, timeout=10)
            result = response.json()
            if result["status"] == "1":
                route = result["route"]
                paths = route["paths"][0]
                return {
                    "total_distance": paths["distance"],
                    "total_time": paths["time"],
                    "steps": paths["steps"],
                    "strategy": route["strategy"]
                }
            else:
                return None
        except Exception as e:
            print(f"Driving route error: {e}")
            return None