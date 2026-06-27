import argparse
import cv2
from moviepy import VideoFileClip
from lane_detector import process_image, process_image_multi_panel

def process_video(input_path, output_path, multi_panel=False):
    print(f"Processing video: {input_path}")
    clip = VideoFileClip(input_path)
    func = process_image_multi_panel if multi_panel else process_image
    processed_clip = clip.image_transform(func)
    processed_clip.write_videofile(output_path, audio=False)
    print(f"Output saved to: {output_path}")

def process_single_image(input_path, output_path, multi_panel=False):
    print(f"Processing image: {input_path}")
    image = cv2.imread(input_path)
    if image is None:
        print(f"Error: Could not read image from {input_path}")
        return
    func = process_image_multi_panel if multi_panel else process_image
    result = func(image)
    cv2.imwrite(output_path, result)
    print(f"Output saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane Detection Pipeline")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--image", type=str, help="Path to input image file")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to output file")
    parser.add_argument("--multi-panel", action="store_true", help="Generate a multi-panel visualization")
    
    args = parser.parse_args()
    
    if args.video:
        process_video(args.video, args.output, args.multi_panel)
    elif args.image:
        if args.output == "output.mp4":
            args.output = "output.jpg"
        process_single_image(args.image, args.output, args.multi_panel)
    else:
        print("Please specify either --video or --image. Use -h for help.")
