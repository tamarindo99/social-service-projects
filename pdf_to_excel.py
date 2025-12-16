import pytesseract
from pdf2image import convert_from_path
import PyPDF2
import re
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import pandas as pd
import cv2
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
import argparse
import json
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pdf_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class ExtractionResult:
    """Data class to store extraction results"""
    file_name: str
    name: str = ""
    control_number: str = ""
    program: str = ""
    start_date: str = ""
    end_date: str = ""
    major: str = ""
    error: Optional[str] = None

class OllamaExtractionManager:
    """Uses Ollama with local models - completely free and local"""
    
    def __init__(self, model: str = "llama2", timeout: int = 120):
        self.model = model
        self.timeout = timeout
        self._check_ollama_installation()
    
    def _check_ollama_installation(self):
        """Check if Ollama is installed and available"""
        try:
            result = subprocess.run(['ollama', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                logger.warning("Ollama not found in PATH. Please install Ollama from https://ollama.ai/")
                self._install_ollama()
            else:
                logger.info(f"Ollama found: {result.stdout.strip()}")
                self._ensure_model_available()
                
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("Ollama not found. Attempting to install...")
            self._install_ollama()
    
    def _install_ollama(self):
        """Attempt to install Ollama"""
        try:
            logger.info("Installing Ollama...")
            if sys.platform == "win32":
                subprocess.run(['powershell', '-c', 'iwr -useb https://ollama.ai/install.ps1 | iex'], 
                             check=True)
            else:
                subprocess.run(['curl', '-fsSL', 'https://ollama.ai/install.sh', '|', 'sh'], 
                             check=True, shell=True)
            logger.info("Ollama installed successfully")
            self._ensure_model_available()
        except Exception as e:
            logger.error(f"Failed to install Ollama: {e}")
            logger.info("Please install Ollama manually from https://ollama.ai/")
    
    def _ensure_model_available(self):
        """Ensure the required model is available"""
        try:
            result = subprocess.run(['ollama', 'list'], 
                                  capture_output=True, text=True, timeout=30)
            
            if self.model not in result.stdout:
                logger.info(f"Downloading model: {self.model}")
                subprocess.run(['ollama', 'pull', self.model], 
                             check=True, timeout=300)
                logger.info(f"Model {self.model} downloaded successfully")
            else:
                logger.info(f"Model {self.model} is available")
                
        except Exception as e:
            logger.error(f"Error ensuring model availability: {e}")
    
    def extract_information(self, text: str) -> Dict[str, str]:
        """Extract information using Ollama LLM"""
        
        # Clean and preprocess text
        cleaned_text = self._preprocess_text(text)
        
        if len(cleaned_text) < 50:
            return self._get_empty_results()
        
        prompt = self._create_extraction_prompt(cleaned_text)
        
        try:
            result = self._query_ollama(prompt)
            return self._parse_ollama_response(result)
            
        except Exception as e:
            logger.error(f"Ollama extraction failed: {e}")
            return self._fallback_extraction(cleaned_text)
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess the extracted text"""
        text = re.sub(r'\s+', ' ', text)
        
        text = re.sub(r'[\[\]_\|]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        if len(text) > 1000:
            text = text[:1000] + "..."
            
        return text.strip()
    
    def _create_extraction_prompt(self, text: str) -> str:
        """Create optimized prompt for information extraction"""
        return f"""
Eres un asistente especializado en extraer información de documentos de servicio social en español. 

INSTRUCCIONES:
1. Extrae SOLO la información solicitada del texto proporcionado
2. Si no encuentras información para algún campo, déjalo vacío
3. Devuelve SOLO el objeto JSON, sin texto adicional
4. Los campos deben estar en español como se especifica

TEXTO DEL DOCUMENTO:
{text}

CAMPOS A EXTRAER:
- nombre: Nombre completo del prestador de servicio (persona)
- numero_control: Número de control (8-9 dígitos)
- programa: Programa o área donde se realizó el servicio(donde se realizo el sevicio social)
- fecha_inicio: Fecha de inicio del servicio(la fecha empieza y termina en 6 meses. Ejemplo: 10-febrero-2016)
- fecha_fin: Fecha de terminación del servicio(la fecha termina despues de 6 meses que empezo. Ejemplo: 10-agosto-2016)
- carrera: Carrera o major del estudiante(carrera que estudia la persona)

FORMATO DE RESPUESTA (JSON):
{{
  "nombre": "",
  "numero_control": "",
  "programa": "",
  "fecha_inicio": "",
  "fecha_fin": "",
  "carrera": ""
}}
"""
    
    def _query_ollama(self, prompt: str) -> str:
        """Query Ollama with the given prompt"""
        try:
            result = subprocess.run([
                'ollama', 'run', self.model, prompt
            ], capture_output=True, text=True, timeout=self.timeout)
            
            if result.returncode == 0:
                return result.stdout.strip()
            else:
                logger.error(f"Ollama command failed: {result.stderr}")
                return ""
                
        except subprocess.TimeoutExpired:
            logger.error(f"Ollama query timed out after {self.timeout} seconds")
            return ""
        except Exception as e:
            logger.error(f"Error querying Ollama: {e}")
            return ""
    
    def _parse_ollama_response(self, response: str) -> Dict[str, str]:
        """Parse Ollama response and extract JSON"""
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)
                
                return {
                    "name": data.get("nombre", "").strip(),
                    "control_number": data.get("numero_control", "").strip(),
                    "program": data.get("programa", "").strip(),
                    "start_date": data.get("fecha_inicio", "").strip(),
                    "end_date": data.get("fecha_fin", "").strip(),
                    "major": data.get("carrera", "").strip()
                }
            else:
                logger.warning("No JSON found in Ollama response")
                return self._extract_fields_from_text(response)
                
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON from Ollama response: {e}")
            return self._extract_fields_from_text(response)
        except Exception as e:
            logger.error(f"Error parsing Ollama response: {e}")
            return self._get_empty_results()
    
    def _extract_fields_from_text(self, text: str) -> Dict[str, str]:
        """Fallback: try to extract fields from text response"""
        results = self._get_empty_results()
        
        patterns = {
            "control_number": r'(\d{6,8})',
            "start_date": r'(\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            "end_date": r'(\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
        }
        
        for field, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                results[field] = matches[0]
        
        return results
    
    def _fallback_extraction(self, text: str) -> Dict[str, str]:
        """Fallback extraction using patterns for Mexican social service certificates"""
        logger.info("Using fallback pattern extraction for social service certificates")
        
        results = self._get_empty_results()
        
        # Name patterns - look for "el C." or "la C." followed by name
        name_patterns = [
            r'(?:el|la)\s+C\.\s+([A-Za-záéíóúñÁÉÍÓÚÑ\s]+?)(?=\s+con\s+No\.|\s+con\s+número|\s+con\s+no\.)',
            r'C\.\s+([A-Za-záéíóúñÁÉÍÓÚÑ\s]+?)(?=\s+con\s+No\.|\s+con\s+número)',
            r'el\s+([A-Za-záéíóúñÁÉÍÓÚÑ\s]+?)(?=\s+con\s+No\.|\s+con\s+número)',
            r'la\s+([A-Za-záéíóúñÁÉÍÓÚÑ\s]+?)(?=\s+con\s+No\.|\s+con\s+número)'
        ]
        
        # Control number patterns
        control_patterns = [
            r'No\.?\s*de\s*control\s*:?\s*(\d{6,9})',
            r'número\s*de\s*control\s*:?\s*(\d{6,9})',
            r'control\s*:?\s*(\d{6,9})',
            r'No\.?\s*control\s*:?\s*(\d{6,9})'
        ]
        
        # Major patterns
        major_patterns = [
            r'carrera\s+de\s+([^,.\n]+)',
            r'de\s+la\s+carrera\s+de\s+([^,.\n]+)',
            r'alumno\s+de\s+la\s+carrera\s+de\s+([^,.\n]+)',
            r'carrera\s+:\s*([^,.\n]+)'
        ]
        
        # Program/Activities patterns
        program_patterns = [
            r'desempeñando\s+actividades\s+de\s+([^,.\n]+?)(?=\.|,|\n|cubriendo)',
            r'desarrollando\s+las\s+siguientes\s+actividades:\s*([^.]+\.[^.]+?)(?=\.|\n|cubriendo)',
            r'en\s+el\s+programa:\s*([^,.\n]+)',
            r'realizó\s+su\s+Servicio\s+Social\s+en\s+([^,.\n]+?)(?=,|\n|desempeñando)'
        ]
        
        # Date patterns
        start_date_patterns = [
            r'del\s+(\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            r'período\s+comprendido\s+del\s+(\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            r'desde\s+el\s+(\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            r'del\s+(\d{1,2}/\d{1,2}/\d{4})'
        ]
        
        end_date_patterns = [
            r'al\s+(\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            r'hasta\s+el\s+(\d{1,2}\s+de\s+[a-z]+\s+de\s+\d{4})',
            r'al\s+(\d{1,2}/\d{1,2}/\d{4})'
        ]
        
        # Hours patterns
        hours_patterns = [
            r'cubriendo\s+un\s+total\s+de\s+(\d+)\s+horas',
            r'total\s+de\s+(\d+)\s+horas',
            r'(\d+)\s+horas'
        ]
        
        # Apply patterns
        patterns = {
            "name": name_patterns,
            "control_number": control_patterns,
            "major": major_patterns,
            "program": program_patterns,
            "start_date": start_date_patterns,
            "end_date": end_date_patterns,
            "hours": hours_patterns
        }
        
        for field, field_patterns in patterns.items():
            for pattern in field_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    results[field] = matches[0].strip()
                    break
        
        return results
    
    def _get_empty_results(self) -> Dict[str, str]:
        """Return empty results dictionary"""
        return {
            "name": "",
            "control_number": "",
            "program": "",
            "start_date": "",
            "end_date": "",
            "major": ""
        }

class PDFProcessor:
    """Main class for PDF processing operations"""
    
    def __init__(self, max_threads: int = 2, ollama_model: str = "llama2"):
        self.max_threads = max_threads
        self.ollama_extractor = OllamaExtractionManager(model=ollama_model)
        self.stats = {
            'total_files': 0,
            'successful': 0,
            'failed': 0,
            'processing_time': 0
        }
    
    def calculate_optimal_threads(self, num_files: int) -> int:
        """Calculate optimal number of threads based on available files"""
        optimal_threads = min(num_files, self.max_threads)
        return max(1, optimal_threads)
    
    def detect_pdf_type(self, pdf_path: Path) -> str:
        """Detects whether the PDF is text-based or scanned"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                page = reader.pages[0]
                text = page.extract_text()
                
                if len(text.strip()) < 50:
                    return "scanned"
                else:
                    return "text"
        except Exception as e:
            logger.warning(f"Could not detect PDF type for {pdf_path}: {e}")
            return "scanned"
    
    def pdf_to_text(self, pdf_path: Path) -> str:
        """Extracts text from text-based PDFs using PyPDF2"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
            return ""
    
    def pdf_to_text_ocr(self, pdf_path: Path) -> str:
        """Converts scanned PDF to text using OCR"""
        text = ""
        try:
            images = convert_from_path(pdf_path)
            
            for i, image in enumerate(images):
                text += f"\n--- Page {i+1} ---\n"
                text += pytesseract.image_to_string(image, lang='spa')
            
            return text
        except Exception as e:
            logger.error(f"Error in OCR for {pdf_path}: {e}")
            return ""
    
    def pdf_to_text_advanced(self, pdf_path: Path) -> str:
        """Extracts text from both text-based and scanned PDFs"""
        pdf_type = self.detect_pdf_type(pdf_path)
        
        if pdf_type == "text":
            return self.pdf_to_text(pdf_path)
        else:
            return self.pdf_to_text_ocr(pdf_path)
    
    def extract_information(self, text: str) -> Dict[str, str]:
        """Extract information from text using Ollama AI"""
        return self.ollama_extractor.extract_information(text)
    
    def process_single_pdf(self, pdf_path: Path) -> ExtractionResult:
        """Process a single PDF file and return extraction result"""
        start_time = time.time()
        
        try:
            extracted_text = self.pdf_to_text_advanced(pdf_path)
            
            if not extracted_text.strip():
                return ExtractionResult(
                    file_name=pdf_path.name,
                    error="No text extracted"
                )
            
            data = self.extract_information(extracted_text)
            
            processing_time = time.time() - start_time
            logger.debug(f"Processed {pdf_path.name} in {processing_time:.2f}s")
            
            return ExtractionResult(
                file_name=pdf_path.name,
                name=data.get("name", ""),
                control_number=data.get("control_number", ""),
                program=data.get("program", ""),
                start_date=data.get("start_date", ""),
                end_date=data.get("end_date", ""),
                major=data.get("major", "")
            )
            
        except Exception as e:
            logger.error(f"Error processing {pdf_path.name}: {e}")
            return ExtractionResult(
                file_name=pdf_path.name,
                error=str(e)
            )
    
    def process_pdfs_in_directory(self, directory: Path) -> List[ExtractionResult]:
        """Process all PDF files in a directory"""
        pdf_files = list(directory.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in directory: {directory}")
            return []
        
        optimal_threads = self.calculate_optimal_threads(len(pdf_files))
        results = []
        
        logger.info(f"Processing {len(pdf_files)} PDFs in {directory} using {optimal_threads} threads")
        
        with ThreadPoolExecutor(max_workers=optimal_threads) as executor:
            future_to_pdf = {
                executor.submit(self.process_single_pdf, pdf_path): pdf_path 
                for pdf_path in pdf_files
            }
            
            for future in as_completed(future_to_pdf):
                pdf_path = future_to_pdf[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    if result.error:
                        logger.warning(f"Failed to process {pdf_path.name}: {result.error}")
                        self.stats['failed'] += 1
                    else:
                        logger.info(f"Successfully processed {pdf_path.name}")
                        self.stats['successful'] += 1
                        
                except Exception as e:
                    logger.error(f"Unexpected error processing {pdf_path.name}: {e}")
                    results.append(ExtractionResult(file_name=pdf_path.name, error=str(e)))
                    self.stats['failed'] += 1
        
        self.stats['total_files'] += len(pdf_files)
        return results
    
    def results_to_dataframe(self, results: List[ExtractionResult]) -> pd.DataFrame:
        """Convert extraction results to pandas DataFrame"""
        data = []
        for result in results:
            data.append([
                result.file_name,
                result.name,
                result.control_number,
                result.program,
                result.start_date,
                result.end_date,
                result.major,
                result.error or ""
            ])
        
        return pd.DataFrame(data, columns=[
            'File Name', 'Name', 'Control Number', 'Program', 
            'Start Date', 'End Date', 'Major', 'Error'
        ])
    
    def create_excel_report(self, results: List[ExtractionResult], filename: str) -> str:
        """Create Excel file from extraction results"""
        try:
            df = self.results_to_dataframe(results)
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='Extracted Data')
                
                worksheet = writer.sheets['Extracted Data']
                for column in worksheet.columns:
                    max_length = 0
                    column_letter = column[0].column_letter
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column_letter].width = adjusted_width
            
            return f"✅ Excel file created: {filename} (Total records: {len(results)})"
            
        except Exception as e:
            error_msg = f"❌ Error creating Excel file: {e}"
            logger.error(error_msg)
            return error_msg
    
    def process_all_subdirectories(self, main_directory: Path) -> Dict[str, List[ExtractionResult]]:
        """Process all subdirectories in the main directory"""
        if not main_directory.exists():
            raise FileNotFoundError(f"Directory '{main_directory}' does not exist")
        
        subdirectories = [main_directory] + [d for d in main_directory.rglob('*') if d.is_dir()]
        all_results = {}
        
        logger.info(f"Found {len(subdirectories)} directories to process")
        
        total_start = time.time()
        
        for subdir in subdirectories:
            logger.info(f"{'='*60}")
            logger.info(f"Processing directory: {subdir}")
            logger.info(f"{'='*60}")
            
            start_time = time.time()
            results = self.process_pdfs_in_directory(subdir)

            sorted_results = sorted(results, key=lambda x: str(x.control_number)[-4:])

            end_time = time.time()
            
            excel_filename = f"{subdir.name}_report.xlsx"
            result_message = self.create_excel_report(sorted_results, excel_filename)
            logger.info(result_message)
            
            processing_time = end_time - start_time
            logger.info(f"Time for {subdir.name}: {processing_time:.2f} seconds")
            
            all_results[subdir.name] = sorted_results
        
        total_end = time.time()
        total_time = total_end - total_start
        
        logger.info(f"{'='*60}")
        logger.info(f"COMPLETED: All directories processed in {total_time:.2f} seconds")
        logger.info(f"Total files: {self.stats['total_files']}, "
                   f"Successful: {self.stats['successful']}, "
                   f"Failed: {self.stats['failed']}")
        logger.info(f"{'='*60}")
        
        return all_results

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Extract information from PDF files using Ollama AI')
    parser.add_argument('--directory', '-d', help='Main folder path containing PDFs')
    parser.add_argument('--threads', '-t', type=int, default=2, help='Number of threads (default: 2)')
    parser.add_argument('--model', '-m', default='llama2', help='Ollama model to use (default: llama2)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    if args.directory:
        pdf_directory = Path(args.directory)
    else:
        directory_input = input("Enter main folder path: ").strip()
        pdf_directory = Path(directory_input)
    
    if args.threads != 2:
        threads = args.threads
    else:
        try:
            threads_input = input("Enter number of threads (default 2): ").strip()
            threads = int(threads_input) if threads_input else 1
        except ValueError:
            threads = 2
    
    if threads < 1:
        logger.warning("Thread count cannot be less than 1, setting to 1")
        threads = 1
    
    try:
        processor = PDFProcessor(max_threads=threads, ollama_model=args.model)
        results = processor.process_all_subdirectories(pdf_directory)
        
        print("\n" + "="*60)
        print("PROCESSING SUMMARY")
        print("="*60)
        print(f"Total directories processed: {len(results)}")
        print(f"Total PDF files processed: {processor.stats['total_files']}")
        print(f"Successfully extracted: {processor.stats['successful']}")
        print(f"Failed: {processor.stats['failed']}")
        print(f"AI Model used: {args.model}")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
