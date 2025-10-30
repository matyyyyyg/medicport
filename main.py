from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime
from contextlib import asynccontextmanager
import hashlib
import json
import random
import re
import shutil
import traceback

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup diagnostics"""
    import os
    print("\n" + "="*60)
    print("STARTUP DIAGNOSTICS")
    print("="*60)
    print(f"Current directory: {os.getcwd()}")
    print(f"Files in directory: {os.listdir('.')}")
    print(f"Racks loaded: {len(racks)}")
    print(f"Shelves loaded: {len(shelves)}")
    print(f"VSUs loaded: {len(virtual_units)}")
    print(f"Items loaded: {len(items)}")
    print(f"Robots loaded: {len(robots)}")
    print("="*60 + "\n")
    yield
    

app = FastAPI(title="Sequential Stock-in System - MedicPort", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VSU_HORIZONTAL_GAP = 10  # 10mm gap between VSUs
VSU_TOP_CLEARANCE = 0.3  # 0.3mm gap from item top to shelf
WIDTH_TOLERANCE = 5  # ±5mm tolerance for width matching when stacking
HEIGHT_TOLERANCE = 5  # ±5mm tolerance for height matching when stacking

def safe_parse_datetime(dt_string: str) -> datetime:
    try:
        return datetime.fromisoformat(dt_string)
    except ValueError:
        fixed_string = re.sub(r'\.(\d{6})\d+', r'.\1', dt_string)
        try:
            return datetime.fromisoformat(fixed_string)
        except:
            fixed_string = re.sub(r'\.\d+', '', dt_string)
            return datetime.fromisoformat(fixed_string)

class Position(BaseModel):
    x: float
    y: float
    z: float = 0

class Dimensions(BaseModel):
    width: float
    height: float
    depth: float
    
    @property
    def volume(self):
        return self.width * self.height * self.depth

class ScannerInput(BaseModel):
    Barcode: str
    Batch: str
    Exp: str
    Width: float
    Height: float
    Depth: float
    Weight: float = 0
    DeliveryId: Optional[str] = None

class VirtualStorageUnit(BaseModel):
    id: int
    code: str
    dimensions: Dimensions
    position: Position
    shelf_id: int
    rack_id: int
    items: List[int] = []
    occupied: bool = False

class Shelf(BaseModel):
    id: int
    rack_id: int
    name: str
    dimensions: Dimensions
    position: Position
    virtual_units: List[int] = []

class Rack(BaseModel):
    id: int
    name: str
    shelf_ids: List[int] = []

class Robot(BaseModel):
    id: str
    position: Position
    status: str = "IDLE"
    battery: int = 100
    current_task_id: Optional[str] = None

class ItemMetadata(BaseModel):
    product_id: int
    barcode: str
    dimensions: Dimensions
    weight: float
    expiration: datetime
    batch: str
    delivery_id: str
    warehouse_id: int = 1

class Item(BaseModel):
    id: int
    metadata: ItemMetadata
    vsu_id: Optional[int] = None
    stock_index: int = 0

class Task(BaseModel):
    id: str
    item_id: int
    destination_vsu_id: int
    robot_id: str
    status: str = "pending"
    score: float = 0
    created_at: datetime = Field(default_factory=datetime.now)

def load_robots_from_file():
    """Load robot data from robot_post.json"""
    try:
        with open('robot_post.json', 'r') as f:
            robot_data = json.load(f)
        
        loaded_robots = {}
        for robot_id, robot_info in robot_data.items():
            pos = robot_info.get('position', {})
            loaded_robots[robot_id] = Robot(
                id=robot_id,
                position=Position(
                    x=pos.get('x', 0),
                    y=pos.get('y', 0),
                    z=pos.get('z', 0)
                ),
                status=robot_info.get('status', 'IDLE'),
                battery=robot_info.get('battery', 100),
                current_task_id=robot_info.get('current_task_id')
            )
        print(f"Loaded {len(loaded_robots)} robots from robot_post.json")
        return loaded_robots
    except FileNotFoundError:
        print("robot_post.json not found, using default robots")
        return {
            "R1": Robot(id="R1", position=Position(x=400, y=100, z=0)),
            "R2": Robot(id="R2", position=Position(x=900, y=100, z=0))
        }
    except Exception as e:
        print(f"Error loading robot_post.json: {e}, using default robots")
        return {
            "R1": Robot(id="R1", position=Position(x=400, y=100, z=0)),
            "R2": Robot(id="R2", position=Position(x=900, y=100, z=0))
        }

def save_robots_to_file():
    """Save current robot states to robot_post.json"""
    try:
        robot_data = {}
        for robot_id, robot in robots.items():
            robot_data[robot_id] = {
                "position": {
                    "x": robot.position.x,
                    "y": robot.position.y,
                    "z": robot.position.z
                },
                "status": robot.status,
                "battery": robot.battery,
                "current_task_id": robot.current_task_id
            }
        
        with open('robot_post.json', 'w') as f:
            json.dump(robot_data, f, indent=2)
        
        print(f"Saved robot states to robot_post.json")
        return True
    except Exception as e:
        print(f"Error saving robots: {e}")
        return False

racks: Dict[int, Rack] = {}
shelves: Dict[int, Shelf] = {}
virtual_units: Dict[int, VirtualStorageUnit] = {}
items: Dict[int, Item] = {}
tasks: Dict[str, Task] = {}
task_counter = 0
item_counter = 0
vsu_counter = 28  # Start after existing VSUs

robots: Dict[str, Robot] = load_robots_from_file()

INPUT_POSITION = Position(x=650, y=50, z=0)
OUTPUT_POSITIONS = [
    Position(x=650, y=50, z=0),   # Output 1 (can add more)
]
DEFAULT_WEIGHT = 0.1  # Default weight for new/unknown products
product_weights: Dict[int, float] = {}  # Product weights from ML model (0.1 to 1.0)
progress = {"total_boxes": 0, "completed": 0, "failed": 0, "current_box": 0}


def load_product_weights():
    """Load product weights from weights.json (updated by ML model during optimization)"""
    global product_weights
    
    try:
        with open('weights.json', 'r') as f:
            weights_data = json.load(f)
        
        # Expected format: {"product_weights": {"1": 0.8, "2": 0.5, ...}}
        if "product_weights" in weights_data:
            for product_id_str, weight in weights_data["product_weights"].items():
                product_weights[int(product_id_str)] = float(weight)
            print(f"Loaded {len(product_weights)} product weights from weights.json")
        else:
            print("No 'product_weights' key in weights.json")
            
    except FileNotFoundError:
        print("weights.json not found - all products will use default weight (0.1)")
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in weights.json: {e}")
    except Exception as e:
        print(f"Error loading weights.json: {e}")

def get_product_weight(product_id: int) -> float:
    """Get product weight (0.1 to 1.0), returns default 0.1 for unknown products"""
    return product_weights.get(product_id, DEFAULT_WEIGHT)

def find_nearest_output(position: Position) -> Position:
    """Find the nearest output position to a given position"""
    if not OUTPUT_POSITIONS:
        return INPUT_POSITION  # Fallback
    
    nearest = OUTPUT_POSITIONS[0]
    min_distance = manhattan_distance(position, nearest)
    
    for output_pos in OUTPUT_POSITIONS[1:]:
        distance = manhattan_distance(position, output_pos)
        if distance < min_distance:
            min_distance = distance
            nearest = output_pos
    
    return nearest

def manhattan_distance(pos1: Position, pos2: Position) -> float:
    return abs(pos1.x - pos2.x) + abs(pos1.y - pos2.y)

def get_product_id_from_barcode(barcode: str) -> int:
    for item in items.values():
        if item.metadata.barcode == barcode:
            return item.metadata.product_id
    hash_value = hashlib.md5(barcode.encode()).hexdigest()
    return int(hash_value[:8], 16) % 10000

def assign_robot(task: Task, destination_position: Position) -> str:
    """Assign robot based on total distance (current → input → destination)"""
    available = [r for r in robots.values() if r.status == "IDLE"]
    if not available:
        raise HTTPException(status_code=503, detail="No available robots")
    
    # Calculate total travel distance for each robot
    best_robot = None
    best_distance = float('inf')
    
    for robot in available:
        # Distance: robot current position → input → destination
        to_input = manhattan_distance(robot.position, INPUT_POSITION)
        input_to_dest = manhattan_distance(INPUT_POSITION, destination_position)
        total_distance = to_input + input_to_dest
        
        if total_distance < best_distance:
            best_distance = total_distance
            best_robot = robot
    
    best_robot.status = "BUSY"
    best_robot.current_task_id = task.id
    task.robot_id = best_robot.id
    
    # Save robot state immediately after assignment
    save_robots_to_file()
    
    return best_robot.id

def can_stack_in_vsu(item: Item, vsu: VirtualStorageUnit) -> bool:
    """Check if item can stack in existing VSU"""
    if not vsu.items:
        return False
    
    # Must be same product
    first_item = items[vsu.items[0]]
    if first_item.metadata.product_id != item.metadata.product_id:
        return False
    
    # Check width matches (±5mm tolerance)
    width_diff = abs(item.metadata.dimensions.width - first_item.metadata.dimensions.width)
    if width_diff > WIDTH_TOLERANCE:
        print(f"      VSU {vsu.code}: Width mismatch ({width_diff}mm > {WIDTH_TOLERANCE}mm tolerance)")
        return False
    
    # Check height matches (±5mm tolerance)
    height_diff = abs(item.metadata.dimensions.height - first_item.metadata.dimensions.height)
    if height_diff > HEIGHT_TOLERANCE:
        print(f"      VSU {vsu.code}: Height mismatch ({height_diff}mm > {HEIGHT_TOLERANCE}mm tolerance)")
        return False
    
    # CRITICAL: Check if depth fits in VSU
    # Calculate total depth already used
    total_depth_used = sum(items[i].metadata.dimensions.depth for i in vsu.items)
    
    # Check if new item's depth fits in remaining space
    remaining_depth = vsu.dimensions.depth - total_depth_used
    
    if item.metadata.dimensions.depth > remaining_depth:
        print(f"      VSU {vsu.code}: Not enough depth (need {item.metadata.dimensions.depth}mm, only {remaining_depth}mm available)")
        return False
    
    print(f"      VSU {vsu.code}: CAN STACK! (depth {remaining_depth}mm available)")
    return True

def find_vsu_for_stacking(item: Item) -> Optional[VirtualStorageUnit]:
    """Find existing VSU where item can stack"""
    product_id = item.metadata.product_id
    
    # Debug: Find all VSUs with same product
    matching_product_vsus = []
    for vsu in virtual_units.values():
        if vsu.items:
            first_item = items[vsu.items[0]]
            if first_item.metadata.product_id == product_id:
                matching_product_vsus.append(vsu)
    
    print(f"Looking for stacking VSU for Product {product_id}")
    print(f"   Found {len(matching_product_vsus)} VSUs with same product")
    
    # Check each matching VSU
    for vsu in virtual_units.values():
        if can_stack_in_vsu(item, vsu):
            print(f"   STACKING in VSU {vsu.code} (has {len(vsu.items)} items)")
            return vsu
    
    print(f"   No suitable VSU found - will create new")
    return None

def calculate_next_vsu_position(shelf: Shelf, item_width: float) -> Optional[float]:
    """Calculate X position for new VSU on shelf"""
    shelf_start = shelf.position.x
    shelf_end = shelf_start + shelf.dimensions.width
    
    # Get existing VSUs on this shelf
    shelf_vsus = [virtual_units[vid] for vid in shelf.virtual_units]
    
    if not shelf_vsus:
        # First VSU on shelf
        return shelf_start
    
    # Find rightmost VSU
    rightmost = max(shelf_vsus, key=lambda v: v.position.x + v.dimensions.width)
    next_x = rightmost.position.x + rightmost.dimensions.width + VSU_HORIZONTAL_GAP
    
    # Check if fits
    if next_x + item_width <= shelf_end:
        return next_x
    
    return None

def create_new_vsu(item: Item, shelf: Shelf) -> Optional[VirtualStorageUnit]:
    """Create new VSU for item on shelf"""
    global vsu_counter
    
    # Calculate position
    x_pos = calculate_next_vsu_position(shelf, item.metadata.dimensions.width)
    if x_pos is None:
        return None
    
    # VSU dimensions
    vsu_width = item.metadata.dimensions.width
    vsu_height = shelf.dimensions.height - VSU_TOP_CLEARANCE  # Leave 0.3mm clearance
    vsu_depth = shelf.dimensions.depth
    
    vsu_counter += 1
    
    new_vsu = VirtualStorageUnit(
        id=vsu_counter,
        code=f"vu{vsu_counter}",
        dimensions=Dimensions(width=vsu_width, height=vsu_height, depth=vsu_depth),
        position=Position(x=x_pos, y=shelf.position.y, z=shelf.position.z),
        shelf_id=shelf.id,
        rack_id=shelf.rack_id,
        items=[],
        occupied=False
    )
    
    virtual_units[new_vsu.id] = new_vsu
    shelf.virtual_units.append(new_vsu.id)
    
    return new_vsu

def find_or_create_vsu_for_item(item: Item) -> Optional[VirtualStorageUnit]:
    """
    FIXED: Find existing VSU to stack, or create new VSU on SMALLEST suitable shelf
    
    Priority Order:
    1. Stacking (same product) - ALWAYS FIRST
    2. Smallest shelf height - SPACE EFFICIENCY
    3. Scoring (weight/demand) - TIEBREAKER for same-height shelves
    """
    
    # STEP 1: Try stacking first (UNCHANGED)
    stacking_vsu = find_vsu_for_stacking(item)
    if stacking_vsu:
        print(f"   Using existing VSU for stacking")
        return stacking_vsu
    
    print(f"   No stacking VSU found - evaluating shelves for new VSU...")
    
    # STEP 2: Need new VSU - find all suitable shelves
    suitable_shelves = []
    
    for shelf in shelves.values():
        # Check if item fits in shelf height (with clearance)
        if item.metadata.dimensions.height > shelf.dimensions.height - VSU_TOP_CLEARANCE:
            continue
        
        # Check if shelf has horizontal space for new VSU
        next_x = calculate_next_vsu_position(shelf, item.metadata.dimensions.width)
        if next_x is not None:
            suitable_shelves.append(shelf)
    
    if not suitable_shelves:
        print(f"   No suitable shelves found")
        return None
    
    print(f"   Found {len(suitable_shelves)} suitable shelves")
    
    # STEP 3: Sort by smallest height first (space efficiency)
    suitable_shelves.sort(key=lambda s: s.dimensions.height)
    print(f"   Sorted shelves by height: {[f'{s.name}(H={s.dimensions.height})' for s in suitable_shelves[:5]]}")
    
    # STEP 4: FIXED - Prioritize smallest height, use scoring as tiebreaker
    best_shelf = None
    best_score = float('-inf')
    smallest_height = float('inf')
    
    for shelf in suitable_shelves:
        # Create a VIRTUAL VSU (preview) to calculate score
        x_pos = calculate_next_vsu_position(shelf, item.metadata.dimensions.width)
        if x_pos is None:
            continue
        
        virtual_vsu = VirtualStorageUnit(
            id=-1,  # Temporary ID for scoring
            code=f"preview_{shelf.id}",
            dimensions=Dimensions(
                width=item.metadata.dimensions.width,
                height=shelf.dimensions.height - VSU_TOP_CLEARANCE,
                depth=shelf.dimensions.depth
            ),
            position=Position(
                x=x_pos,
                y=shelf.position.y,
                z=shelf.position.z
            ),
            shelf_id=shelf.id,
            rack_id=shelf.rack_id,
            items=[],
            occupied=False
        )
        
        # Calculate placement score for this shelf
        score = calculate_placement_score(item, virtual_vsu)
        
        print(f"      Shelf {shelf.name}: H={shelf.dimensions.height}mm, Score={score:.2f}")
        
        # FIX: Always prefer smaller shelf height (space efficiency priority)
        # Only use score if heights are equal (tiebreaker for weight/demand)
        if shelf.dimensions.height < smallest_height:
            # Found a smaller shelf - ALWAYS take it!
            best_shelf = shelf
            best_score = score
            smallest_height = shelf.dimensions.height
            print(f"         → NEW BEST (smaller shelf!)")
        elif shelf.dimensions.height == smallest_height and score > best_score:
            # Same height, but better score - take it (weight/demand matters here!)
            best_shelf = shelf
            best_score = score
            print(f"         → NEW BEST (better score, same height)")
    
    if not best_shelf:
        print(f"   No shelf scored positively")
        return None
    
    print(f"   WINNER: Shelf {best_shelf.name} (H={best_shelf.dimensions.height}mm) with score {best_score:.2f}")
    
    # STEP 5: Actually create VSU on the winning shelf
    new_vsu = create_new_vsu(item, best_shelf)
    if new_vsu:
        print(f"   Created VSU {new_vsu.code} on {best_shelf.name}")
    
    return new_vsu

def calculate_placement_score(item: Item, vsu: VirtualStorageUnit) -> float:
    """Calculate placement score (higher = better)"""
    score = 0
    
    # Stacking bonus (same product) - HIGHEST PRIORITY
    if vsu.items:
        first_item = items[vsu.items[0]]
        if first_item.metadata.product_id == item.metadata.product_id:
            score += 100
    
    # Weight-based placement (higher weight = closer to output)
    # Weight range: 0.1 (low demand) to 1.0 (high demand)
    product_id = item.metadata.product_id
    weight = get_product_weight(product_id)
    
    # Find nearest output position
    nearest_output = find_nearest_output(vsu.position)
    
    # Calculate distance from VSU to nearest output
    distance_to_output = manhattan_distance(vsu.position, nearest_output)
    
    # High-weight products should be closer to output
    # Lower distance = higher score for high-weight products
    # Score formula: weight × (1 / distance) × scaling_factor
    # Add small constant to avoid division by zero
    if distance_to_output > 0:
        proximity_score = weight * (1000.0 / distance_to_output)
        score += proximity_score
    
    # Alternative: Height-based scoring for high-weight products
    # Lower shelves are easier for robots to access
    shelf = shelves[vsu.shelf_id]
    max_height = max(s.position.z for s in shelves.values()) if shelves else 1
    height_factor = (max_height - shelf.position.z) / max_height if max_height > 0 else 0
    score += weight * height_factor * 50
    
    # Space efficiency (tighter fit = better)
    width_diff = abs(vsu.dimensions.width - item.metadata.dimensions.width)
    score -= width_diff * 0.1
    
    return score

def save_warehouse_state():
    """Save warehouse state to ml_robot_updated.json in the original format"""
    try:
        # Build warehouse structure matching original format
        warehouse_data = {
            "Warehouses": [],
            "ItemPlacements": [],
            "Items": [],
            "Restrictions": []
        }
        
        # Build Warehouses array
        warehouse = {
            "Id": 1,
            "Name": "Virtual MedicPort Storage",
            "Note": "Storage PoC ML",
            "Type": "MedicPort Robot V1",
            "StorageUnits": []
        }
        
        # Build StorageUnits (Racks)
        for rack in racks.values():
            storage_unit = {
                "Id": rack.id,
                "ChildUnitsType": [],
                "UnitType": "Rack",
                "Text": rack.name,
                "VirtualSuDimensions": [],
                "SuDimensions": None
            }
            
            # Build ChildUnitsType (Shelves)
            for shelf_id in rack.shelf_ids:
                if shelf_id not in shelves:
                    continue
                    
                shelf = shelves[shelf_id]
                child_unit = {
                    "Id": shelf.id,
                    "ChildUnitsType": None,
                    "UnitType": "Shelf",
                    "Text": shelf.name,
                    "VirtualSuDimensions": [],
                    "SuDimensions": {
                        "Id": 0,
                        "Width": shelf.dimensions.width,
                        "Height": shelf.dimensions.height,
                        "Depth": shelf.dimensions.depth,
                        "Weight": 40000,
                        "CoordinateX": shelf.position.x,
                        "CoordinateY": shelf.position.y,
                        "CoordinateZ": shelf.position.z
                    }
                }
                
                # Build VirtualSuDimensions (VSUs)
                for vsu_id in shelf.virtual_units:
                    if vsu_id not in virtual_units:
                        continue
                        
                    vsu = virtual_units[vsu_id]
                    vsu_data = {
                        "Id": vsu.id,
                        "Width": vsu.dimensions.width,
                        "Height": vsu.dimensions.height,
                        "Depth": vsu.dimensions.depth,
                        "Code": vsu.code,
                        "CoordinateX": vsu.position.x,
                        "CoordinateY": vsu.position.y,
                        "CoordinateZ": vsu.position.z,
                        "Volume": vsu.dimensions.volume
                    }
                    child_unit["VirtualSuDimensions"].append(vsu_data)
                
                storage_unit["ChildUnitsType"].append(child_unit)
            
            warehouse["StorageUnits"].append(storage_unit)
        
        warehouse_data["Warehouses"].append(warehouse)
        
        # Build Items array
        for item in items.values():
            item_data = {
                "ProductID": item.metadata.product_id,
                "Barcode": item.metadata.barcode,
                "Width": item.metadata.dimensions.width,
                "Height": item.metadata.dimensions.height,
                "Depth": item.metadata.dimensions.depth,
                "Weight": item.metadata.weight,
                "Expiration": item.metadata.expiration.isoformat(),
                "Batch": item.metadata.batch,
                "DeliveryId": item.metadata.delivery_id,
                "WarehouseID": item.metadata.warehouse_id
            }
            warehouse_data["Items"].append(item_data)
        
        # Build ItemPlacements array
        for item in items.values():
            placement = {
                "VSURelation": {
                    "VSUnitId": item.vsu_id if item.vsu_id else None,
                    "WarehouseId": item.metadata.warehouse_id
                },
                "ProductId": item.metadata.product_id,
                "ItemMetadata": {
                    "ProductID": item.metadata.product_id,
                    "Barcode": item.metadata.barcode,
                    "Width": item.metadata.dimensions.width,
                    "Height": item.metadata.dimensions.height,
                    "Depth": item.metadata.dimensions.depth,
                    "Weight": item.metadata.weight,
                    "Expiration": item.metadata.expiration.isoformat(),
                    "Batch": item.metadata.batch,
                    "DeliveryId": item.metadata.delivery_id,
                    "WarehouseID": item.metadata.warehouse_id
                },
                "IND": True,
                "StockIndex": item.stock_index,
                "ReservationId": None
            }
            warehouse_data["ItemPlacements"].append(placement)
        
        with open('ml_robot_updated.json', 'w') as f:
            json.dump(warehouse_data, f, indent=2)
        
        print("Saved warehouse state to ml_robot_updated.json")
    except Exception as e:
        print(f"Error saving warehouse: {e}")
        traceback.print_exc()

def load_warehouse():
    """Load warehouse data from ml_robot.json with its actual structure"""
    global item_counter, vsu_counter
    
    try:
        import os
        if not os.path.exists('ml_robot.json'):
            print("ml_robot.json not found! Please ensure the file exists in the same directory.")
            return False
        
        with open('ml_robot.json', 'r') as f:
            data = json.load(f)
        
        print(f"Loading warehouse data...")
        print(f"JSON keys found: {list(data.keys())}")
        
        # Parse Warehouses structure
        warehouses = data.get("Warehouses", [])
        if not warehouses:
            print("No warehouses found in JSON!")
            return False
        
        warehouse = warehouses[0]  # Use first warehouse
        print(f"Loading warehouse: {warehouse.get('Name', 'Unknown')}")
        
        rack_id_counter = 1
        shelf_id_counter = 1
        
        # Parse StorageUnits (these are Racks)
        for storage_unit in warehouse.get("StorageUnits", []):
            rack_id = storage_unit["Id"]
            rack_name = storage_unit.get("Text", f"Rack {rack_id}")
            
            rack_shelf_ids = []
            
            # Parse ChildUnitsType (these are Shelves)
            for child_unit in storage_unit.get("ChildUnitsType", []):
                shelf_id = child_unit["Id"]
                shelf_name = child_unit.get("Text", f"shelf_{shelf_id}")
                shelf_dims = child_unit.get("SuDimensions", {})
                
                # Create shelf
                shelf = Shelf(
                    id=shelf_id,
                    rack_id=rack_id,
                    name=shelf_name,
                    dimensions=Dimensions(
                        width=shelf_dims.get("Width", 0),
                        height=shelf_dims.get("Height", 0),
                        depth=shelf_dims.get("Depth", 0)
                    ),
                    position=Position(
                        x=shelf_dims.get("CoordinateX", 0),
                        y=shelf_dims.get("CoordinateY", 0),
                        z=shelf_dims.get("CoordinateZ", 0)
                    ),
                    virtual_units=[]
                )
                
                # Parse VirtualSuDimensions (these are VSUs)
                for vsu_data in child_unit.get("VirtualSuDimensions", []):
                    vsu_id = vsu_data["Id"]
                    vsu = VirtualStorageUnit(
                        id=vsu_id,
                        code=vsu_data.get("Code", f"vu{vsu_id}"),
                        dimensions=Dimensions(
                            width=vsu_data.get("Width", 0),
                            height=vsu_data.get("Height", 0),
                            depth=vsu_data.get("Depth", 0)
                        ),
                        position=Position(
                            x=vsu_data.get("CoordinateX", 0),
                            y=vsu_data.get("CoordinateY", 0),
                            z=vsu_data.get("CoordinateZ", 0)
                        ),
                        shelf_id=shelf_id,
                        rack_id=rack_id,
                        items=[],
                        occupied=False
                    )
                    virtual_units[vsu_id] = vsu
                    shelf.virtual_units.append(vsu_id)
                    vsu_counter = max(vsu_counter, vsu_id)
                
                shelves[shelf_id] = shelf
                rack_shelf_ids.append(shelf_id)
            
            # Create rack
            rack = Rack(
                id=rack_id,
                name=rack_name,
                shelf_ids=rack_shelf_ids
            )
            racks[rack_id] = rack
        
        print(f"  ✓ Loaded {len(racks)} racks")
        print(f"  ✓ Loaded {len(shelves)} shelves")
        print(f"  ✓ Loaded {len(virtual_units)} VSUs")
        
        # Parse ItemPlacements (these contain the actual items with their locations)
        item_placements = data.get("ItemPlacements", [])
        
        for idx, placement in enumerate(item_placements, start=1):
            item_id = idx
            
            # Get item metadata from placement
            item_metadata = placement.get("ItemMetadata", {})
            if not item_metadata:
                print(f"    Skipping item {idx}: no metadata")
                continue
            
            # Get VSU location
            vsu_relation = placement.get("VSURelation", {})
            vsu_id = vsu_relation.get("VSUnitId")
            stock_index = placement.get("StockIndex", 0)
            
            # Parse expiration date
            exp_str = item_metadata.get("Expiration", "2025-12-31T00:00:00")
            
            try:
                item = Item(
                    id=item_id,
                    metadata=ItemMetadata(
                        product_id=item_metadata.get("ProductID", 0),
                        barcode=item_metadata.get("Barcode", ""),
                        dimensions=Dimensions(
                            width=item_metadata.get("Width", 0),
                            height=item_metadata.get("Height", 0),
                            depth=item_metadata.get("Depth", 0)
                        ),
                        weight=item_metadata.get("Weight", 0),
                        expiration=safe_parse_datetime(exp_str),
                        batch=item_metadata.get("Batch", ""),
                        delivery_id=item_metadata.get("DeliveryId", ""),
                        warehouse_id=item_metadata.get("WarehouseID", 1)
                    ),
                    vsu_id=vsu_id,
                    stock_index=stock_index
                )
                
                items[item_id] = item
                item_counter = max(item_counter, item_id)
                
                # Add item to VSU if placed
                if vsu_id and vsu_id in virtual_units:
                    vsu = virtual_units[vsu_id]
                    if item_id not in vsu.items:
                        vsu.items.append(item_id)
                        vsu.occupied = True
            except Exception as e:
                print(f"    Error loading item {idx}: {e}")
                continue
        
        print(f"  ✓ Loaded {len(items)} items")
        
        print(f"Warehouse loaded successfully!")
        print(f"   {len(racks)} racks | {len(shelves)} shelves | {len(virtual_units)} VSUs | {len(items)} items")
        return True
        
    except FileNotFoundError:
        print(f"ml_robot.json not found in current directory!")
        print(f"   Current directory: {os.getcwd()}")
        return False
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in ml_robot.json: {e}")
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"Error loading warehouse: {e}")
        traceback.print_exc()
        return False

# Load warehouse on startup
print("🚀 Starting Sequential Stock-in System")
warehouse_loaded = load_warehouse()
if not warehouse_loaded:
    print("WARNING: Warehouse data not loaded! Server will start but functionality limited.")

# Load product weights from ML model
load_product_weights()

print(f"{len(robots)} robots ready")


@app.post("/stockin/suggest")
async def suggest_placement(scanner_input: ScannerInput):
    """Suggest optimal placement for incoming item"""
    global item_counter, task_counter
    
    try:
        # Create item
        item_counter += 1
        product_id = get_product_id_from_barcode(scanner_input.Barcode)
        
        item = Item(
            id=item_counter,
            metadata=ItemMetadata(
                product_id=product_id,
                barcode=scanner_input.Barcode,
                dimensions=Dimensions(
                    width=scanner_input.Width,
                    height=scanner_input.Height,
                    depth=scanner_input.Depth
                ),
                weight=scanner_input.Weight,
                expiration=safe_parse_datetime(scanner_input.Exp),
                batch=scanner_input.Batch,
                delivery_id=scanner_input.DeliveryId or "UNKNOWN"
            )
        )
        
        items[item.id] = item
        
        # Find or create VSU
        target_vsu = find_or_create_vsu_for_item(item)
        
        if not target_vsu:
            raise HTTPException(status_code=400, detail="No suitable storage location found")
        
        # Calculate placement score
        score = calculate_placement_score(item, target_vsu)
        
        # Create task
        task_counter += 1
        task_id = f"TASK_{task_counter:03d}"
        
        task = Task(
            id=task_id,
            item_id=item.id,
            destination_vsu_id=target_vsu.id,
            robot_id="",  # Will be assigned
            score=score
        )
        
        tasks[task_id] = task
        
        # Assign robot
        robot_id = assign_robot(task, target_vsu.position)
        
        # Get location details
        shelf = shelves[target_vsu.shelf_id]
        rack = racks[shelf.rack_id]
        
        # Update progress
        progress["total_boxes"] += 1
        
        # Determine if this is a new VSU or stacking
        is_new_vsu = len(target_vsu.items) == 0
        
        return {
            "task_id": task_id,
            "robot": robot_id,
            "placement": {
                "rack": rack.name,
                "shelf": shelf.name,
                "vsu_code": target_vsu.code,
                "vsu_id": target_vsu.id,
                "stock_index": 0 if is_new_vsu else len(target_vsu.items),
                "coordinates": {
                    "x": int(target_vsu.position.x),
                    "y": int(target_vsu.position.y),
                    "z": int(target_vsu.position.z)
                }
            },
            "is_new_vsu": is_new_vsu
        }
        
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

@app.post("/task/{task_id}/complete")
async def complete_task(task_id: str):
    """Mark task as completed and update warehouse state"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    task = tasks[task_id]
    
    if task.status == "completed":
        return {"message": "Task already completed", "task_id": task_id}
    
    try:
        # Update task status
        task.status = "completed"
        
        # Get item and VSU
        item = items[task.item_id]
        vsu = virtual_units[task.destination_vsu_id]
        
        # Add item to VSU
        if item.id not in vsu.items:
            vsu.items.append(item.id)
            item.vsu_id = vsu.id
            item.stock_index = len(vsu.items) - 1
        
        vsu.occupied = True
        
        # FREE THE ROBOT - Move to destination and set IDLE
        robot = robots.get(task.robot_id)
        if robot:
            robot.position = Position(
                x=vsu.position.x,
                y=vsu.position.y,
                z=vsu.position.z
            )
            robot.status = "IDLE"  # Robot is now available
            robot.current_task_id = None
            
            # Save robot state to file
            save_robots_to_file()
        
        # Update progress
        progress["completed"] += 1
        progress["current_box"] += 1
        
        # Save warehouse state
        save_warehouse_state()
        
        return {
            "status": "success",
            "task_id": task_id,
            "message": "Task completed successfully",
            "robot_freed": robot.id if robot else None,
            "robot_status": robot.status if robot else None,
            "robot_position": {
                "x": robot.position.x,
                "y": robot.position.y,
                "z": robot.position.z
            } if robot else None,
            "item": {
                "id": item.id,
                "barcode": item.metadata.barcode,
                "vsu": vsu.code,
                "stock_index": item.stock_index
            },
            "progress": progress
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to complete task: {str(e)}")

@app.post("/task/{task_id}/fail")
async def fail_task(task_id: str, reason: Optional[str] = "Unknown error"):
    """Mark task as failed and free the robot"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    task = tasks[task_id]
    
    if task.status in ["completed", "failed"]:
        return {"message": f"Task already {task.status}", "task_id": task_id}
    
    try:
        # Update task status
        task.status = "failed"
        
        # FREE THE ROBOT - Return to input position and set IDLE
        robot = robots.get(task.robot_id)
        if robot:
            robot.position = INPUT_POSITION  # Robot returns to input
            robot.status = "IDLE"  # Robot is now available
            robot.current_task_id = None
            
            # Save robot state to file
            save_robots_to_file()
        
        # Update progress
        progress["failed"] += 1
        progress["current_box"] += 1
        
        return {
            "status": "failed",
            "task_id": task_id,
            "reason": reason,
            "robot_freed": robot.id if robot else None,
            "robot_status": robot.status if robot else None,
            "robot_position": {
                "x": INPUT_POSITION.x,
                "y": INPUT_POSITION.y,
                "z": INPUT_POSITION.z
            },
            "robot_returned_to": "INPUT_POSITION",
            "progress": progress
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to mark task as failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "warehouse_loaded": len(virtual_units) > 0,
        "robots_available": sum(1 for r in robots.values() if r.status == "IDLE"),
        "total_vsus": len(virtual_units)
    }

@app.get("/robots/status")
async def get_robots_status():
    """Get current status and position of all robots"""
    return {
        "robots": [
            {
                "id": robot.id,
                "status": robot.status,
                "position": {
                    "x": robot.position.x,
                    "y": robot.position.y,
                    "z": robot.position.z
                },
                "battery": robot.battery,
                "current_task": robot.current_task_id,
                "available": robot.status == "IDLE"
            }
            for robot in robots.values()
        ],
        "summary": {
            "total_robots": len(robots),
            "idle": sum(1 for r in robots.values() if r.status == "IDLE"),
            "busy": sum(1 for r in robots.values() if r.status == "BUSY"),
            "error": sum(1 for r in robots.values() if r.status == "ERROR")
        }
    }

@app.get("/tasks/status")
async def get_tasks_status():
    """Get all tasks with their status"""
    task_list = []
    
    for task in tasks.values():
        item = items.get(task.item_id)
        vsu = virtual_units.get(task.destination_vsu_id)
        
        task_info = {
            "task_id": task.id,
            "status": task.status,
            "robot_id": task.robot_id,
            "created_at": task.created_at.isoformat(),
            "item": {
                "id": item.id,
                "barcode": item.metadata.barcode if item else None,
                "product_id": item.metadata.product_id if item else None
            } if item else None,
            "destination": {
                "vsu_id": vsu.id,
                "vsu_code": vsu.code,
                "position": {
                    "x": vsu.position.x,
                    "y": vsu.position.y,
                    "z": vsu.position.z
                }
            } if vsu else None
        }
        task_list.append(task_info)
    
    # Sort by creation time (newest first)
    task_list.sort(key=lambda t: t["created_at"], reverse=True)
    
    return {
        "tasks": task_list,
        "summary": {
            "total": len(tasks),
            "pending": sum(1 for t in tasks.values() if t.status == "pending"),
            "completed": sum(1 for t in tasks.values() if t.status == "completed"),
            "failed": sum(1 for t in tasks.values() if t.status == "failed")
        }
    }

@app.get("/tasks/{task_id}")
async def get_task_details(task_id: str):
    """Get detailed information about a specific task"""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    task = tasks[task_id]
    item = items.get(task.item_id)
    vsu = virtual_units.get(task.destination_vsu_id)
    robot = robots.get(task.robot_id)
    
    shelf = None
    rack = None
    if vsu:
        shelf = shelves.get(vsu.shelf_id)
        if shelf:
            rack = racks.get(shelf.rack_id)
    
    return {
        "task": {
            "id": task.id,
            "status": task.status,
            "created_at": task.created_at.isoformat(),
            "score": task.score
        },
        "item": {
            "id": item.id,
            "barcode": item.metadata.barcode,
            "product_id": item.metadata.product_id,
            "dimensions": {
                "width": item.metadata.dimensions.width,
                "height": item.metadata.dimensions.height,
                "depth": item.metadata.dimensions.depth
            },
            "batch": item.metadata.batch,
            "expiration": item.metadata.expiration.isoformat(),
            "stock_index": item.stock_index
        } if item else None,
        "destination": {
            "vsu_id": vsu.id,
            "vsu_code": vsu.code,
            "shelf": shelf.name if shelf else None,
            "rack": rack.name if rack else None,
            "position": {
                "x": vsu.position.x,
                "y": vsu.position.y,
                "z": vsu.position.z
            }
        } if vsu else None,
        "robot": {
            "id": robot.id,
            "status": robot.status,
            "position": {
                "x": robot.position.x,
                "y": robot.position.y,
                "z": robot.position.z
            },
            "battery": robot.battery
        } if robot else None
    }

@app.get("/warehouse/stats")
async def get_warehouse_stats():
    """Get comprehensive warehouse statistics"""
    
    # VSU statistics
    total_vsus = len(virtual_units)
    occupied_vsus = sum(1 for vsu in virtual_units.values() if vsu.occupied)
    empty_vsus = total_vsus - occupied_vsus
    
    # Items per VSU
    vsu_utilization = {}
    for vsu in virtual_units.values():
        if vsu.items:
            vsu_utilization[vsu.code] = len(vsu.items)
    
    # Shelf statistics
    shelves_with_vsus = sum(1 for shelf in shelves.values() if shelf.virtual_units)
    empty_shelves = len(shelves) - shelves_with_vsus
    
    # Product diversity
    unique_products = len(set(item.metadata.product_id for item in items.values()))
    
    return {
        "warehouse": {
            "total_racks": len(racks),
            "total_shelves": len(shelves),
            "empty_shelves": empty_shelves,
            "shelves_in_use": shelves_with_vsus
        },
        "vsus": {
            "total": total_vsus,
            "occupied": occupied_vsus,
            "empty": empty_vsus,
            "utilization_percentage": round((occupied_vsus / total_vsus * 100), 1) if total_vsus > 0 else 0
        },
        "items": {
            "total_items": len(items),
            "unique_products": unique_products,
            "average_items_per_product": round(len(items) / unique_products, 1) if unique_products > 0 else 0
        },
        "top_vsus": sorted(
            [{"vsu": k, "items": v} for k, v in vsu_utilization.items()],
            key=lambda x: x["items"],
            reverse=True
        )[:10],
        "progress": progress
    }

@app.post("/warehouse/commit")
async def commit_warehouse():
    """
    Make the updated warehouse permanent by replacing original file
    WARNING: This overwrites ml_robot.json with ml_robot_updated.json
    """
    import os
    
    if not os.path.exists('ml_robot_updated.json'):
        raise HTTPException(status_code=404, detail="No updated warehouse file found")
    
    try:
        # Backup original if not already backed up
        if not os.path.exists('ml_robot_backup.json'):
            shutil.copy('ml_robot.json', 'ml_robot_backup.json')
        
        # Replace original with updated
        shutil.copy('ml_robot_updated.json', 'ml_robot.json')
        
        return {
            "status": "success",
            "message": "Warehouse changes committed permanently",
            "backup": "ml_robot_backup.json",
            "active": "ml_robot.json",
            "note": "Changes will persist after server restart"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to commit: {str(e)}")

@app.post("/warehouse/rollback")
async def rollback_warehouse():
    """
    Restore warehouse from backup (undo all changes)
    WARNING: This reverts to original ml_robot.json
    """
    import os
    
    if not os.path.exists('ml_robot_backup.json'):
        raise HTTPException(status_code=404, detail="No backup file found")
    
    try:
        # Restore from backup
        shutil.copy('ml_robot_backup.json', 'ml_robot.json')
        
        # Remove updated file
        if os.path.exists('ml_robot_updated.json'):
            os.remove('ml_robot_updated.json')
        
        return {
            "status": "success",
            "message": "Warehouse rolled back to original state",
            "note": "Restart server to load original data"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to rollback: {str(e)}")

@app.post("/weights/reload")
async def reload_weights():
    """
    Reload product weights from weights.json
    Call this after nightly ML optimization updates the weights
    """
    try:
        load_product_weights()
        
        return {
            "status": "success",
            "message": "Product weights reloaded successfully",
            "total_products": len(product_weights),
            "default_weight": DEFAULT_WEIGHT,
            "sample_weights": dict(list(product_weights.items())[:5]) if product_weights else {}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload weights: {str(e)}")

@app.get("/weights/status")
async def get_weights_status():
    """
    Get current product weights status
    """
    return {
        "total_products_with_weights": len(product_weights),
        "default_weight": DEFAULT_WEIGHT,
        "weight_range": {
            "min": min(product_weights.values()) if product_weights else DEFAULT_WEIGHT,
            "max": max(product_weights.values()) if product_weights else DEFAULT_WEIGHT,
        },
        "sample_weights": dict(list(product_weights.items())[:10]) if product_weights else {},
        "output_positions": [
            {"x": pos.x, "y": pos.y, "z": pos.z} for pos in OUTPUT_POSITIONS
        ]
    }


# Track performance statistics
performance_stats = {
    "endpoints": {},
    "total_requests": 0,
    "start_time": datetime.now()
}

def update_performance_stats(endpoint: str, duration: float, status_code: int):
    """Update performance statistics for an endpoint"""
    if endpoint not in performance_stats["endpoints"]:
        performance_stats["endpoints"][endpoint] = {
            "count": 0,
            "total_time": 0,
            "min_time": float('inf'),
            "max_time": 0,
            "success_count": 0,
            "error_count": 0
        }
    
    stats = performance_stats["endpoints"][endpoint]
    stats["count"] += 1
    stats["total_time"] += duration
    stats["min_time"] = min(stats["min_time"], duration)
    stats["max_time"] = max(stats["max_time"], duration)
    stats["avg_time"] = stats["total_time"] / stats["count"]
    
    if 200 <= status_code < 300:
        stats["success_count"] += 1
    else:
        stats["error_count"] += 1
    
    performance_stats["total_requests"] += 1

@app.middleware("http")
async def performance_monitoring_middleware(request: Request, call_next):
    """
    PERFORMANCE MONITORING MIDDLEWARE
    
    Automatically tracks timing for ALL endpoints
    
    Features:
    - Measures execution time in milliseconds
    - Color-coded console output ()
    - Adds X-Process-Time-Ms header to response
    - Tracks statistics (min/max/avg)
    - Warns about slow endpoints (>500ms)
    """
    import time
    start_time = time.time()
    
    # Log incoming request with timestamp
    timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    print(f"\n{'='*80}")
    print(f"[{timestamp}] {request.method} {request.url.path}")
    
    # Process the request
    response = await call_next(request)
    
    # Calculate duration
    duration = time.time() - start_time
    duration_ms = duration * 1000
    
    # Add timing headers (visible to client!)
    response.headers["X-Process-Time"] = f"{duration:.6f}"
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
    
    # Color-coded logging based on speed
    if duration_ms < 100:
        icon = ""
        label = "FAST"
    elif duration_ms < 500:
        icon = ""
        label = "OK"
    elif duration_ms < 1000:
        icon = ""
        label = "SLOW"
    else:
        icon = ""
        label = "VERY SLOW"
    
    # Log the result
    print(f"{icon} {request.method} {request.url.path}")
    print(f"   Status: {response.status_code}")
    print(f"   Duration: {duration_ms:.2f}ms ({label})")
    
    # Warn about slow endpoints
    if duration_ms > 500:
        print(f"   WARNING: Slow endpoint detected!")
        print(f"   Consider optimization")
    
    # Update statistics
    endpoint = f"{request.method} {request.url.path}"
    update_performance_stats(endpoint, duration, response.status_code)
    
    print(f"{'='*80}\n")
    
    return response

@app.get("/performance/stats")
async def get_performance_stats():
    """
    Get comprehensive performance statistics
    
    Returns timing data for all endpoints:
    - Request counts
    - Min/Max/Average times
    - Success/Error rates
    - Sorted by average time (slowest first)
    """
    uptime = (datetime.now() - performance_stats["start_time"]).total_seconds()
    
    # Sort endpoints by average time (slowest first)
    sorted_endpoints = sorted(
        performance_stats["endpoints"].items(),
        key=lambda x: x[1]["avg_time"],
        reverse=True
    )
    
    endpoint_list = []
    for endpoint, stats in sorted_endpoints:
        endpoint_list.append({
            "endpoint": endpoint,
            "calls": stats["count"],
            "times_ms": {
                "min": round(stats["min_time"] * 1000, 2),
                "max": round(stats["max_time"] * 1000, 2),
                "avg": round(stats["avg_time"] * 1000, 2)
            },
            "success_rate": round(stats["success_count"] / stats["count"] * 100, 1) if stats["count"] > 0 else 0
        })
    
    return {
        "summary": {
            "total_requests": performance_stats["total_requests"],
            "unique_endpoints": len(performance_stats["endpoints"]),
            "uptime_seconds": round(uptime, 2),
            "requests_per_minute": round((performance_stats["total_requests"] / uptime * 60), 2) if uptime > 0 else 0
        },
        "endpoints": endpoint_list
    }

@app.get("/performance/slowest")
async def get_slowest_endpoints(limit: int = 10):
    """
    Get the slowest endpoints
    
    Useful for finding bottlenecks
    """
    sorted_endpoints = sorted(
        performance_stats["endpoints"].items(),
        key=lambda x: x[1]["avg_time"],
        reverse=True
    )[:limit]
    
    return {
        "slowest_endpoints": [
            {
                "endpoint": endpoint,
                "avg_time_ms": round(stats["avg_time"] * 1000, 2),
                "max_time_ms": round(stats["max_time"] * 1000, 2),
                "count": stats["count"]
            }
            for endpoint, stats in sorted_endpoints
        ]
    }

@app.post("/performance/reset")
async def reset_performance_stats():
    """
    Reset all performance statistics
    
    Useful for starting fresh after making optimizations
    """
    global performance_stats
    performance_stats = {
        "endpoints": {},
        "total_requests": 0,
        "start_time": datetime.now()
    }
    return {
        "status": "success",
        "message": "Performance statistics reset",
        "reset_at": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
