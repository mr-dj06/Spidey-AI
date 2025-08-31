import traceback
import os
import tempfile
import time
import requests
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import google.generativeai as genai
from typing import Dict, List

from services.tts_murf import generate_tts_with_murf # type: ignore
from services.tts_murf_ws import stream_tts_with_murf_ws, get_active_session_count, cleanup_all_sessions
from services.spiderman import SPIDERMAN_PROMPT

from fastapi import WebSocket, WebSocketDisconnect
import uuid
from datetime import datetime

import aiohttp
import asyncio

# Load ENV & Configure APIs
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ASSEMBLY_API_KEY = os.getenv("ASSEMBLY_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")

if not GEMINI_API_KEY or not ASSEMBLY_API_KEY or not MURF_API_KEY:
    raise RuntimeError("❗ Missing one or more API keys in environment variables")

genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# Chat history file
CHAT_HISTORY_FILE = "chat_history.json"

# Create audio recordings directory
RECORDINGS_DIR = Path("audio_recordings")
RECORDINGS_DIR.mkdir(exist_ok=True)

# Load chat history from JSON file
def load_chat_history() -> Dict[str, List[dict]]:
    try:
        with open(CHAT_HISTORY_FILE, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

# Save chat history to JSON file
def save_chat_history(history: Dict[str, List[dict]]):
    with open(CHAT_HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

# Initialize chat history
chat_history: Dict[str, List[dict]] = load_chat_history()

# FastAPI App
app = FastAPI(title="30-Days-of-AI-Voice-Agents – Day 16")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve Static Files
static_path = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_path), name="static")

# --- NEW: stream Gemini tokens helper ---
async def stream_gemini_response(text: str, websocket: WebSocket):
    """
    Stream Gemini response and then convert to speech with improved error handling
    """
    try:
        # Check TTS session limit before starting LLM
        active_sessions = await get_active_session_count()
        if active_sessions >= 2:
            print(f"⚠️ High TTS load ({active_sessions} active), will use fallback if needed")
        
        # Your existing Gemini streaming code here
        # For example:
        # genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        # model = genai.GenerativeModel('gemini-pro')

        # Spiderman persona
        persona_prompt=f"{SPIDERMAN_PROMPT}\n\nUser: {text}\nSpiderman:"
        
        # Stream the response
        response = gemini_model.generate_content(persona_prompt, stream=True)
        full_response = ""
        
        for chunk in response:
            if chunk.text:
                full_response += chunk.text
                # Send streaming text to client
                await websocket.send_text(json.dumps({
                    "type": "llm_delta",
                    "text": chunk.text
                }))
        
        # Signal LLM completion
        await websocket.send_text(json.dumps({
            "type": "llm_done",
            "full_text": full_response
        }))
        
        print(f"🤖 Generated response ({len(full_response)} chars): {full_response[:100]}...")
        
        # Convert to speech with improved error handling
        print("🎤 Starting TTS conversion...")
        await stream_tts_with_murf_ws(
            text=full_response,
            websocket=websocket,
            voice_id="en-US-miles",  # or your preferred voice
            sample_rate=44100,
            max_retries=2,
            use_unique_context=True  # Use unique context to avoid limit issues
        )
        
    except Exception as e:
        print(f"❌ Error in Gemini response: {e}")
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": "AI processing failed"
        }))
        raise

@app.on_event("startup")
async def startup_event():
    print("🚀 Application starting up...")
    # Your other startup code here

@app.on_event("shutdown")
async def shutdown_event():
    print("🛑 Application shutting down...")
    await cleanup_all_sessions()

@app.get("/", response_class=HTMLResponse)
async def root():
    # return FileResponse(static_path / "audio.html") # for day 16 receive audio chunks
    return FileResponse(static_path / "spidey.html") # for day 24
    return FileResponse(static_path / "serve.html") # for day 22 or 23
    # return FileResponse(static_path / "transcribe.html") # for day 17
    # return FileResponse(static_path / "index.html") # default file response

FALLBACK_MESSAGE="I'm having trouble connecting right now."

# Core LLM Endpoint (handles both text & audio)
@app.post("/llm/query")
async def query_llm(
    text: str = Form(None),
    file: UploadFile = File(None)
):
    """
    Handles either:
    1. Text input
    2. Audio input (transcribed via AssemblyAI)
    """
    try:
        # Case 1: If audio file is provided
        if file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(await file.read())
                tmp_path = tmp.name

            # Upload to AssemblyAI
            try:
                headers = {"authorization": ASSEMBLY_API_KEY}
                upload_url = "https://api.assemblyai.com/v2/upload"
                with open(tmp_path, "rb") as f:
                    upload_resp = requests.post(upload_url, headers=headers, data=f)
                audio_url = upload_resp.json()["upload_url"]
            except Exception as e:
                print("upload failed due to=> ", e)
                return {"services": FALLBACK_MESSAGE}

            # Start transcription
            try:
                transcript_url = "https://api.assemblyai.com/v2/transcript"
                transcript_req = {"audio_url": audio_url}
                transcript_resp = requests.post(transcript_url, json=transcript_req, headers=headers)
                transcript_id = transcript_resp.json()["id"]
            except Exception as e:
                print("transcription failed due to=> ",e)
                return {"services": FALLBACK_MESSAGE}

            # Poll until complete
            while True:
                poll_resp = requests.get(f"{transcript_url}/{transcript_id}", headers=headers)
                status = poll_resp.json()["status"]
                if status == "completed":
                    text = poll_resp.json()["text"]
                    break
                elif status == "error":
                    raise HTTPException(status_code=500, detail="Transcription failed")
                time.sleep(2)

        if not text:
            raise HTTPException(status_code=400, detail="No text or audio provided")

        # Step 2: Send text to Gemini
        try:
            gemini_resp = gemini_model.generate_content(text)
            ai_text = gemini_resp.text.strip()
        except Exception as e:
            print("error from gemini ai due to => ", e)
            return {"services": FALLBACK_MESSAGE}

        # Step 3: Send AI text to Murf for TTS
        murf_audio_url = generate_tts_with_murf(ai_text)
        return {
            "transcribed_text": text if file else None,
            "ai_text": ai_text,
            "audio_url": murf_audio_url
        }

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/agent/chat/{session_id}")
async def chat_with_history(
    session_id: str,
    text: str = Form(None),
    file: UploadFile = File(None)
):
    """
    Handles conversational chat with history using session_id.
    1. Transcribe audio if provided
    2. Fetch and append to chat history
    3. Query LLM with combined history and new input
    4. Store response in history
    5. Return TTS audio
    """
    try:
        # Initialize chat history for session if not exists
        if session_id not in chat_history:
            chat_history[session_id] = []

        # Step 1: Transcribe audio if provided
        if file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(await file.read())
                tmp_path = tmp.name

            # Upload to AssemblyAI
            headers = {"authorization": ASSEMBLY_API_KEY}
            upload_url = "https://api.assemblyai.com/v2/upload"
            with open(tmp_path, "rb") as f:
                upload_resp = requests.post(upload_url, headers=headers, data=f)
            audio_url = upload_resp.json()["upload_url"]

            # Start transcription
            transcript_url = "https://api.assemblyai.com/v2/transcript"
            transcript_req = {"audio_url": audio_url}
            transcript_resp = requests.post(transcript_url, json=transcript_req, headers=headers)
            transcript_id = transcript_resp.json()["id"]

            # Poll until complete
            while True:
                poll_resp = requests.get(f"{transcript_url}/{transcript_id}", headers=headers)
                status = poll_resp.json()["status"]
                if status == "completed":
                    text = poll_resp.json()["text"]
                    break
                elif status == "error":
                    raise HTTPException(status_code=500, detail="Transcription failed")
                time.sleep(2)

        if not text:
            raise HTTPException(status_code=400, detail="No text or audio provided")

        # Step 2: Fetch chat history and append new user message
        history = chat_history[session_id]
        history.append({"role": "user", "content": text})
        save_chat_history(chat_history)

        # Step 3: Combine history and new message for LLM
        conversation = ""
        for message in history:
            role = "User" if message["role"] == "user" else "Assistant"
            conversation += f"{role}: {message['content']}\n"
        conversation += "Assistant: "

        # Step 4: Query Gemini with conversation history
        gemini_resp = gemini_model.generate_content(conversation)
        ai_text = gemini_resp.text.strip()

        # Step 5: Append assistant response to history
        history.append({"role": "assistant", "content": ai_text})
        save_chat_history(chat_history)

        # Step 6: Generate TTS for assistant response
        murf_audio_url = generate_tts_with_murf(ai_text)

        return {
            "transcribed_text": text if file else None,
            "ai_text": ai_text,
            "audio_url": murf_audio_url,
            "session_id": session_id
        }

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
    
@app.get("/agent/history/{session_id}")
async def get_history(session_id: str):
    return chat_history.get(session_id, [])

# Enhanced WebSocket endpoint for streaming audio
@app.websocket("/ws/audio")
async def audio_streaming_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for streaming audio recording
    1. Accepts WebSocket connection
    2. Receives binary audio data chunks
    3. Saves streaming audio to file
    4. Handles connection lifecycle
    """
    await websocket.accept()
    
    # Generate unique session and file identifiers
    session_id = str(uuid.uuid4())
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_filename = f"streaming_audio_{timestamp}_{session_id[:8]}.wav"
    audio_filepath = RECORDINGS_DIR / audio_filename
    
    print(f"🎙️ New audio streaming session started: {session_id}")
    print(f"📁 Audio will be saved to: {audio_filepath}")
    
    # Send initial confirmation to client
    await websocket.send_text(json.dumps({
        "type": "session_started",
        "session_id": session_id,
        "filename": audio_filename,
        "message": "Audio streaming session started"
    }))
    
    audio_file = None
    total_bytes_received = 0
    chunk_count = 0
    
    try:
        # Open file for binary writing
        audio_file = open(audio_filepath, "wb")
        
        while True:
            try:
                # Receive binary audio data
                audio_data = await websocket.receive_bytes()
                chunk_count += 1
                total_bytes_received += len(audio_data)
                
                # Write audio chunk to file
                audio_file.write(audio_data)
                audio_file.flush()  # Ensure data is written immediately
                
                print(f"📦 Chunk {chunk_count}: Received {len(audio_data)} bytes (Total: {total_bytes_received} bytes)")
                
                # Send acknowledgment back to client
                await websocket.send_text(json.dumps({
                    "type": "chunk_received",
                    "chunk_number": chunk_count,
                    "chunk_size": len(audio_data),
                    "total_bytes": total_bytes_received
                }))
                
            except WebSocketDisconnect:
                print(f"🔌 Client disconnected from session {session_id}")
                break
            except Exception as e:
                print(f"❌ Error processing audio chunk: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error processing audio: {str(e)}"
                }))
                break
                
    except Exception as e:
        print(f"❌ WebSocket connection error: {e}")
    finally:
        # Clean up resources
        if audio_file:
            audio_file.close()
            print(f"💾 Audio file saved: {audio_filepath} ({total_bytes_received} bytes, {chunk_count} chunks)")
        
        # Send final summary to client (if connection still active)
        try:
            await websocket.send_text(json.dumps({
                "type": "session_ended",
                "session_id": session_id,
                "filename": audio_filename,
                "total_bytes": total_bytes_received,
                "total_chunks": chunk_count,
                "message": f"Recording saved successfully with {total_bytes_received} bytes"
            }))
        except:
            pass  # Connection might already be closed
        
        print(f"🏁 Audio streaming session ended: {session_id}")

# Original WebSocket endpoint (kept for compatibility)
@app.websocket("/ws/stream-v3")
async def stream_v3(websocket: WebSocket):
    """
    Improved continuous listening WebSocket with better TTS session management.
    """
    await websocket.accept()
    print("🔗 Continuous listening WebSocket established")
    
    ASSEMBLY_API_KEY = os.getenv("ASSEMBLY_API_KEY")
    if not ASSEMBLY_API_KEY:
        await websocket.send_text(json.dumps({"type": "error", "message": "Missing ASSEMBLY_API_KEY"}))
        await websocket.close()
        return

    # Global session state
    client_active = True
    conversation_count = 0
    
    async def is_client_active():
        """Check if client is still connected"""
        try:
            return client_active and websocket.application_state.value == 1
        except:
            return False
    
    async def safe_send_to_client(data):
        """Safely send data to client"""
        try:
            if await is_client_active():
                if isinstance(data, dict):
                    await websocket.send_text(json.dumps(data))
                else:
                    await websocket.send_text(data)
                return True
        except Exception as e:
            print(f"❌ Client send failed: {e}")
            nonlocal client_active
            client_active = False
        return False

    # Main continuous listening loop
    while await is_client_active():
        conversation_count += 1
        
        # Check TTS session load before starting conversation
        active_tts_sessions = await get_active_session_count()
        if active_tts_sessions > 0:
            print(f"ℹ️ Starting conversation #{conversation_count} (TTS sessions active: {active_tts_sessions})")
        else:
            print(f"\n🎬 Starting conversation #{conversation_count}")
        
        # Create new AAI session for each conversation
        session = None
        aai_ws = None
        
        try:
            session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, connect=30),
                connector=aiohttp.TCPConnector(keepalive_timeout=30)
            )
            
            # Connect to AssemblyAI for this conversation
            aai_url = "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&format_turns=true"
            aai_ws = await session.ws_connect(
                aai_url,
                headers={"Authorization": ASSEMBLY_API_KEY},
                heartbeat=30,
                timeout=30
            )
            print(f"✅ AAI connected for conversation #{conversation_count}")
            
            # Send ready signal to client
            await safe_send_to_client({
                "type": "ready",
                "conversation": conversation_count,
                "message": f"Ready for conversation #{conversation_count}",
                "tts_sessions_active": active_tts_sessions
            })
            
            # Track this conversation's state
            conversation_active = True
            audio_forwarding_active = True
            final_transcript_received = False
            llm_processing_complete = False
            tts_processing = False
            
            async def forward_audio_to_aai():
                """Forward client audio to AssemblyAI for this conversation"""
                nonlocal audio_forwarding_active, conversation_active
                
                print(f"🎤 Starting audio forwarding for conversation #{conversation_count}")
                
                while conversation_active and await is_client_active():
                    try:
                        # Check AAI connection health
                        if aai_ws.closed:
                            print("⚠️ AAI connection closed, stopping audio forwarding")
                            break
                        
                        # Adaptive timeout based on TTS processing
                        timeout = 0.2 if tts_processing else 1.0
                        
                        data = await asyncio.wait_for(
                            websocket.receive_bytes(), 
                            timeout=timeout
                        )
                        
                        # Only forward if conversation is still active and AAI is connected
                        if conversation_active and not aai_ws.closed:
                            await aai_ws.send_bytes(data)
                        else:
                            break
                            
                    except asyncio.TimeoutError:
                        if not conversation_active:
                            break
                        continue
                        
                    except WebSocketDisconnect:
                        print("🔌 Client disconnected during audio forwarding")
                        nonlocal client_active
                        client_active = False
                        conversation_active = False
                        break
                        
                    except Exception as e:
                        print(f"⚠️ Audio forwarding error: {e}")
                        await asyncio.sleep(0.1)
                        continue
                
                audio_forwarding_active = False
                print(f"🔇 Audio forwarding stopped for conversation #{conversation_count}")

            async def process_aai_messages():
                """Process AssemblyAI messages for this conversation"""
                nonlocal final_transcript_received, llm_processing_complete, conversation_active, tts_processing
                
                try:
                    async for msg in aai_ws:
                        if not await is_client_active():
                            break
                        
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                payload = json.loads(msg.data)
                            except:
                                continue
                            
                            mtype = payload.get("type")
                            
                            if mtype == "Begin":
                                sid = payload.get("id", "unknown")
                                print(f"🎬 AAI Session Begin: {sid}")
                                
                            elif mtype == "Turn":
                                txt = payload.get("transcript", "").strip()
                                formatted = payload.get("turn_is_formatted", False)
                                
                                if formatted and txt:
                                    print(f"📝 Final Turn: {txt}")
                                    final_transcript_received = True
                                    
                                    # Send transcript to client
                                    await safe_send_to_client({
                                        "type": "turn_end",
                                        "final_transcript": txt,
                                        "conversation": conversation_count
                                    })
                                    
                                    # Start TTS processing flag
                                    tts_processing = True
                                    
                                    # Process with LLM and TTS
                                    print("🤖 Processing with Gemini...")
                                    try:
                                        await stream_gemini_response(txt, websocket)
                                        llm_processing_complete = True
                                        tts_processing = False
                                        print("✅ LLM and TTS processing complete")
                                        
                                        # Give a moment for audio to start playing
                                        await asyncio.sleep(2)
                                        
                                        # Signal that this conversation is done
                                        await safe_send_to_client({
                                            "type": "conversation_complete",
                                            "conversation": conversation_count,
                                            "message": "Ready for next question"
                                        })
                                        
                                        # End this conversation after successful processing
                                        conversation_active = False
                                        print(f"🏁 Conversation #{conversation_count} marked complete")
                                        return
                                        
                                    except Exception as llm_error:
                                        print(f"❌ LLM/TTS error: {llm_error}")
                                        tts_processing = False
                                        await safe_send_to_client({
                                            "type": "error",
                                            "message": "AI processing failed - please try again"
                                        })
                                        llm_processing_complete = True
                                        conversation_active = False
                                        return
                                
                                else:
                                    # Live partial transcript
                                    if txt:
                                        print(f"\r… {txt}", end="", flush=True)
                                        await safe_send_to_client({
                                            "type": "partial",
                                            "text": txt
                                        })
                                
                                # Always forward raw turn data
                                await safe_send_to_client(msg.data)
                                
                            elif mtype == "Termination":
                                print(f"\n🏁 AAI Session terminated for conversation #{conversation_count}")
                                await safe_send_to_client(msg.data)
                                conversation_active = False
                                return
                                
                            else:
                                # Forward other AAI messages
                                await safe_send_to_client(msg.data)
                        
                        elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSE):
                            print(f"❌ AAI connection issue for conversation #{conversation_count}")
                            conversation_active = False
                            return
                            
                except Exception as e:
                    print(f"❌ AAI message processing error: {e}")
                    conversation_active = False

            # Run both audio forwarding and message processing concurrently
            print(f"🚀 Starting conversation #{conversation_count} tasks")
            
            try:
                results = await asyncio.gather(
                    forward_audio_to_aai(),
                    process_aai_messages(),
                    return_exceptions=True
                )
                
                # Log task results
                for i, result in enumerate(results):
                    if isinstance(result, Exception):
                        task_name = ["audio_forwarding", "message_processing"][i]
                        print(f"⚠️ Task {task_name} failed: {result}")
                        
            except Exception as e:
                print(f"❌ Conversation #{conversation_count} task error: {e}")
            
            # Ensure conversation is marked as inactive
            conversation_active = False
            
            print(f"✅ Conversation #{conversation_count} tasks completed")
            await asyncio.sleep(1)
            
        except Exception as e:
            print(f"❌ Failed to create AAI session for conversation #{conversation_count}: {e}")
            await safe_send_to_client({
                "type": "error", 
                "message": f"Failed to start conversation: {str(e)}"
            })
            await asyncio.sleep(3)
            
        finally:
            # Cleanup AAI WebSocket
            if aai_ws and not aai_ws.closed:
                try:
                    await aai_ws.close()
                except:
                    pass
            
            # Cleanup HTTP session
            if session and not session.closed:
                try:
                    await session.close()
                except:
                    pass

    # Final cleanup
    print(f"🏁 Continuous listening ended after {conversation_count} conversations")
    await cleanup_all_sessions()  # Clean up any remaining TTS sessions
    
    try:
        await websocket.send_text(json.dumps({
            "type": "session_ended",
            "total_conversations": conversation_count
        }))
    except:
        pass
    """
    Truly continuous listening WebSocket that stays active for multiple queries.
    Fixed connection management and proper cleanup.
    """
    await websocket.accept()
    print("🔗 Continuous listening WebSocket established")
    
    ASSEMBLY_API_KEY = os.getenv("ASSEMBLY_API_KEY")
    if not ASSEMBLY_API_KEY:
        await websocket.send_text(json.dumps({"type": "error", "message": "Missing ASSEMBLY_API_KEY"}))
        await websocket.close()
        return

    # Global session state
    client_active = True
    conversation_count = 0
    
    async def is_client_active():
        """Check if client is still connected"""
        try:
            return client_active and websocket.application_state.value == 1
        except:
            return False
    
    async def safe_send_to_client(data):
        """Safely send data to client"""
        try:
            if await is_client_active():
                if isinstance(data, dict):
                    await websocket.send_text(json.dumps(data))
                else:
                    await websocket.send_text(data)
                return True
        except Exception as e:
            print(f"❌ Client send failed: {e}")
            nonlocal client_active
            client_active = False
        return False

    # Main continuous listening loop
    while await is_client_active():
        conversation_count += 1
        print(f"\n🎬 Starting conversation #{conversation_count}")
        
        # Create new AAI session for each conversation
        session = None
        aai_ws = None
        
        try:
            session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, connect=30),
                connector=aiohttp.TCPConnector(keepalive_timeout=30)
            )
            
            # Connect to AssemblyAI for this conversation
            aai_url = "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&format_turns=true"
            aai_ws = await session.ws_connect(
                aai_url,
                headers={"Authorization": ASSEMBLY_API_KEY},
                heartbeat=30,
                timeout=30
            )
            print(f"✅ AAI connected for conversation #{conversation_count}")
            
            # Send ready signal to client
            await safe_send_to_client({
                "type": "ready",
                "conversation": conversation_count,
                "message": f"Ready for conversation #{conversation_count}"
            })
            
            # Track this conversation's state
            conversation_active = True
            audio_forwarding_active = True
            final_transcript_received = False
            llm_processing_complete = False
            tts_processing = False
            
            async def forward_audio_to_aai():
                """Forward client audio to AssemblyAI for this conversation"""
                nonlocal audio_forwarding_active, conversation_active
                
                print(f"🎤 Starting audio forwarding for conversation #{conversation_count}")
                
                while conversation_active and await is_client_active():
                    try:
                        # Check AAI connection health
                        if aai_ws.closed:
                            print("⚠️ AAI connection closed, stopping audio forwarding")
                            break
                        
                        # Non-blocking receive with shorter timeout during TTS
                        timeout = 0.2 if tts_processing else 1.0
                        
                        data = await asyncio.wait_for(
                            websocket.receive_bytes(), 
                            timeout=timeout
                        )
                        
                        # Only forward if conversation is still active and AAI is connected
                        if conversation_active and not aai_ws.closed:
                            await aai_ws.send_bytes(data)
                        else:
                            print("⚠️ Skipping audio forward - conversation ending or AAI closed")
                            break
                            
                    except asyncio.TimeoutError:
                        # No audio data - continue listening unless conversation is done
                        if not conversation_active:
                            break
                        continue
                        
                    except WebSocketDisconnect:
                        print("🔌 Client disconnected during audio forwarding")
                        nonlocal client_active
                        client_active = False
                        conversation_active = False
                        break
                        
                    except ConnectionResetError:
                        print("🔌 Connection reset during audio forwarding")
                        conversation_active = False
                        break
                        
                    except Exception as e:
                        print(f"⚠️ Audio forwarding error: {e}")
                        # Don't break on minor errors, just continue
                        await asyncio.sleep(0.1)
                        continue
                
                audio_forwarding_active = False
                print(f"🔇 Audio forwarding stopped for conversation #{conversation_count}")

            async def process_aai_messages():
                """Process AssemblyAI messages for this conversation"""
                nonlocal final_transcript_received, llm_processing_complete, conversation_active, tts_processing
                
                try:
                    async for msg in aai_ws:
                        if not await is_client_active():
                            break
                        
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            try:
                                payload = json.loads(msg.data)
                            except:
                                continue
                            
                            mtype = payload.get("type")
                            
                            if mtype == "Begin":
                                sid = payload.get("id", "unknown")
                                print(f"🎬 AAI Session Begin: {sid}")
                                
                            elif mtype == "Turn":
                                txt = payload.get("transcript", "").strip()
                                formatted = payload.get("turn_is_formatted", False)
                                
                                if formatted and txt:
                                    print(f"📝 Final Turn: {txt}")
                                    final_transcript_received = True
                                    
                                    # Send transcript to client
                                    await safe_send_to_client({
                                        "type": "turn_end",
                                        "final_transcript": txt,
                                        "conversation": conversation_count
                                    })
                                    
                                    # Start TTS processing flag
                                    tts_processing = True
                                    
                                    # Process with LLM and TTS
                                    print("🤖 Processing with Gemini...")
                                    try:
                                        await stream_gemini_response(txt, websocket)
                                        llm_processing_complete = True
                                        tts_processing = False
                                        print("✅ LLM and TTS processing complete")
                                        
                                        # Give a moment for audio to start playing
                                        await asyncio.sleep(2)
                                        
                                        # Signal that this conversation is done
                                        await safe_send_to_client({
                                            "type": "conversation_complete",
                                            "conversation": conversation_count,
                                            "message": "Ready for next question"
                                        })
                                        
                                        # End this conversation after successful processing
                                        conversation_active = False
                                        print(f"🏁 Conversation #{conversation_count} marked complete")
                                        return
                                        
                                    except Exception as llm_error:
                                        print(f"❌ LLM error: {llm_error}")
                                        tts_processing = False
                                        await safe_send_to_client({
                                            "type": "error",
                                            "message": "LLM processing failed"
                                        })
                                        llm_processing_complete = True
                                        conversation_active = False
                                        return
                                
                                else:
                                    # Live partial transcript
                                    if txt:
                                        print(f"\r… {txt}", end="", flush=True)
                                        await safe_send_to_client({
                                            "type": "partial",
                                            "text": txt
                                        })
                                
                                # Always forward raw turn data
                                await safe_send_to_client(msg.data)
                                
                            elif mtype == "Termination":
                                print(f"\n🏁 AAI Session terminated for conversation #{conversation_count}")
                                await safe_send_to_client(msg.data)
                                conversation_active = False
                                return
                                
                            else:
                                # Forward other AAI messages
                                await safe_send_to_client(msg.data)
                        
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            print(f"❌ AAI WebSocket error for conversation #{conversation_count}")
                            conversation_active = False
                            return
                        
                        elif msg.type == aiohttp.WSMsgType.CLOSE:
                            print(f"🔌 AAI WebSocket closed for conversation #{conversation_count}")
                            conversation_active = False
                            return
                            
                except Exception as e:
                    print(f"❌ AAI message processing error: {e}")
                    conversation_active = False

            # Run both audio forwarding and message processing concurrently
            print(f"🚀 Starting conversation #{conversation_count} tasks")
            
            try:
                # Use gather with return_exceptions to handle task failures gracefully
                results = await asyncio.gather(
                    forward_audio_to_aai(),
                    process_aai_messages(),
                    return_exceptions=True
                )
                
                # Check for exceptions in results
                for i, result in enumerate(results):
                    if isinstance(result, Exception):
                        task_name = ["audio_forwarding", "message_processing"][i]
                        print(f"⚠️ Task {task_name} failed: {result}")
                        
            except Exception as e:
                print(f"❌ Conversation #{conversation_count} task error: {e}")
            
            # Ensure conversation is marked as inactive
            conversation_active = False
            
            # Wait for cleanup
            print(f"✅ Conversation #{conversation_count} tasks completed")
            await asyncio.sleep(1)
            
        except Exception as e:
            print(f"❌ Failed to create AAI session for conversation #{conversation_count}: {e}")
            await safe_send_to_client({
                "type": "error",
                "message": f"Failed to start conversation #{conversation_count}: {str(e)}"
            })
            await asyncio.sleep(3)  # Wait before retry
            
        finally:
            # Cleanup AAI WebSocket
            if aai_ws and not aai_ws.closed:
                try:
                    await aai_ws.close()
                    print(f"🧹 AAI WebSocket closed for conversation #{conversation_count}")
                except:
                    pass
            
            # Cleanup HTTP session
            if session and not session.closed:
                try:
                    await session.close()
                    print(f"🧹 HTTP session closed for conversation #{conversation_count}")
                except:
                    pass
            
            print(f"🧹 Cleanup completed for conversation #{conversation_count}")

    # Final cleanup
    print(f"🏁 Continuous listening ended after {conversation_count} conversations")
    try:
        await websocket.send_text(json.dumps({
            "type": "session_ended",
            "total_conversations": conversation_count
        }))
    except:
        pass