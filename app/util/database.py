from dotenv import load_dotenv
load_dotenv()
import os
from fastapi import Depends, HTTPException
from sqlalchemy import Column, Integer, String, Text
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base

load_dotenv()

Base = declarative_base()

DATABASE_URL = os.getenv("DATABASE_URL")

engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class DentalDisease(Base):
    __tablename__ = "dental_diseases"

    id = Column(Integer, primary_key=True, index=True)
    disease_name = Column(String, unique=True, nullable=False)
    description = Column(Text)
    symptoms = Column(Text)
    causes = Column(Text)
    treatment = Column(Text)
    prevention = Column(Text)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()