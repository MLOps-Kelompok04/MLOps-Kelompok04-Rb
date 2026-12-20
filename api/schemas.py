from pydantic import BaseModel, Field


class RumahInput(BaseModel):
    district: str
    city: str
    bed_rooms: int = Field(ge=1, le=20)
    bath_rooms: int = Field(ge=1, le=20)
    carport: int = Field(ge=0, le=10)
    land_area: float = Field(gt=0)
    building_area: float = Field(gt=0)