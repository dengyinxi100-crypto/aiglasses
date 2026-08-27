from .map_api import MapAPI
from typing import Optional, Dict, Any, List

class RoutePlanner:
    def __init__(self, api_key: str):
        self.map_api = MapAPI(api_key)
        self.current_route = None
        self.current_step = 0
    
    def plan_route(self, start_address: str, end_address: str) -> Optional[Dict[str, Any]]:
        start_info = self.map_api.geocode(start_address)
        end_info = self.map_api.geocode(end_address)
        
        if not start_info or not end_info:
            return None
        
        origin = start_info["location"]
        destination = end_info["location"]
        
        route_data = self.map_api.driving_route(origin, destination)
        if route_data:
            self.current_route = route_data
            self.current_step = 0
            route_data["start_info"] = start_info
            route_data["end_info"] = end_info
        return route_data
    
    def get_current_step(self) -> Optional[Dict[str, Any]]:
        if self.current_route and self.current_step < len(self.current_route["steps"]):
            return self.current_route["steps"][self.current_step]
        return None
    
    def next_step(self) -> Optional[Dict[str, Any]]:
        if self.current_route and self.current_step < len(self.current_route["steps"]) - 1:
            self.current_step += 1
            return self.current_route["steps"][self.current_step]
        return None
    
    def get_route_summary(self) -> Optional[Dict[str, Any]]:
        if not self.current_route:
            return None
        
        total_distance = self.current_route["total_distance"]
        total_time = self.current_route["total_time"]
        
        return {
            "start_address": self.current_route["start_info"]["formatted_address"],
            "end_address": self.current_route["end_info"]["formatted_address"],
            "total_distance_km": round(total_distance / 1000, 2),
            "total_distance_m": total_distance,
            "total_time_seconds": total_time,
            "total_time_minutes": round(total_time / 60, 2),
            "total_steps": len(self.current_route["steps"])
        }
    
    def search_places(self, keywords: str, city: str = "") -> Optional[List[Dict[str, Any]]]:
        return self.map_api.search_poi(keywords, city)
    
    def get_address_from_coords(self, lat: float, lng: float) -> Optional[str]:
        location = f"{lng},{lat}"
        result = self.map_api.reverse_geocode(location)
        if result:
            return result["formatted_address"]
        return None