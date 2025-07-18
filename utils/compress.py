import subprocess

MAX_SIZE_MB = 25

def check_ffmpeg_installed():
    """
    Checks if ffmpeg is installed and accessible from the system PATH.
    Returns:
        bool: True if ffmpeg is available, False otherwise.
    """
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

def compress_audio(input_path, output_path="compressed.mp3"):
    """
    Compresses an audio file to mono channel and 16kHz with reduced bitrate.
    Raises an error if ffmpeg is not available.
    Parameters:
        input_path (str): Path to the input audio file.
        output_path (str): Path where the compressed audio will be saved.
    Returns:
        str: Path to the compressed audio file.
    Raises:
        RuntimeError: If ffmpeg is not installed or compression fails.
    """
    if not check_ffmpeg_installed():
        raise RuntimeError("FFmpeg is not installed or not available in PATH. Please install it and add to system PATH.")

    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", input_path,
            "-ar", "16000", "-ac", "1", "-b:a", "64k", output_path
        ], check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Audio compression failed: {e}")
