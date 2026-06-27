import cv2
import numpy as np

def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def gaussian_blur(img, kernel_size):
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

def canny(img, low_threshold, high_threshold):
    return cv2.Canny(img, low_threshold, high_threshold)

def region_of_interest(img, vertices):
    mask = np.zeros_like(img)
    if len(img.shape) > 2:
        channel_count = img.shape[2]
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def draw_lines(img, lines, color=[0, 0, 255], thickness=10):
    left_lines = []
    right_lines = []
    
    if lines is None:
        return
    
    for line in lines:
        for x1, y1, x2, y2 in line:
            if x2 == x1: # Avoid division by zero
                continue
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            
            # Filter by slope to separate left and right and ignore near-horizontal lines
            if -2.0 < slope < -0.5:
                left_lines.append((slope, intercept))
            elif 0.5 < slope < 2.0:
                right_lines.append((slope, intercept))
    
    y_max = img.shape[0]
    y_min = int(y_max * 0.6) # Horizon line
    
    def draw_lane(lines_list):
        if len(lines_list) > 0:
            avg_slope, avg_intercept = np.mean(lines_list, axis=0)
            try:
                x_min = int((y_min - avg_intercept) / avg_slope)
                x_max = int((y_max - avg_intercept) / avg_slope)
                cv2.line(img, (x_max, y_max), (x_min, y_min), color, thickness)
            except Exception:
                pass
            
    draw_lane(left_lines)
    draw_lane(right_lines)

def hough_lines(img, rho, theta, threshold, min_line_len, max_line_gap):
    lines = cv2.HoughLinesP(img, rho, theta, threshold, np.array([]), minLineLength=min_line_len, maxLineGap=max_line_gap)
    line_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    draw_lines(line_img, lines)
    return line_img

def weighted_img(img, initial_img, alpha=0.8, beta=1., gamma=0.):
    return cv2.addWeighted(initial_img, alpha, img, beta, gamma)

def process_image(image):
    # Dimensions
    height = image.shape[0]
    width = image.shape[1]
    
    # 1. Grayscale
    gray = grayscale(image)
    
    # 2. Gaussian Blur
    blur = gaussian_blur(gray, 5)
    
    # 3. Canny Edge Detection
    edges = canny(blur, 50, 150)
    
    # 4. Region of Interest
    # Define a trapezoid for the lane ahead
    vertices = np.array([[
        (int(width * 0.1), height),
        (int(width * 0.45), int(height * 0.6)),
        (int(width * 0.55), int(height * 0.6)),
        (int(width * 0.95), height)
    ]], dtype=np.int32)
    masked_edges = region_of_interest(edges, vertices)
    
    # 5. Hough Transform
    line_image = hough_lines(masked_edges, rho=2, theta=np.pi/180, threshold=15, min_line_len=40, max_line_gap=20)
    
    # 6. Overlay lines on original image
    result = weighted_img(line_image, image)
    
    return result

def process_image_multi_panel(image):
    # Dimensions
    height = image.shape[0]
    width = image.shape[1]
    
    # 1. Grayscale & Blur
    gray = grayscale(image)
    blur = gaussian_blur(gray, 5)
    
    # 2. Canny Edge Detection
    edges = canny(blur, 50, 150)
    
    # 3. Region of Interest
    vertices = np.array([[
        (int(width * 0.1), height),
        (int(width * 0.45), int(height * 0.6)),
        (int(width * 0.55), int(height * 0.6)),
        (int(width * 0.95), height)
    ]], dtype=np.int32)
    masked_edges = region_of_interest(edges, vertices)
    
    # 4. Hough Transform
    line_image = hough_lines(masked_edges, rho=2, theta=np.pi/180, threshold=15, min_line_len=40, max_line_gap=20)
    
    # 5. Overlay lines on original image
    result = weighted_img(line_image, image)
    
    # Create the multi-panel grid
    h, w = height // 2, width // 2
    
    # Top-Left: Original
    tl = cv2.resize(image, (w, h))
    cv2.putText(tl, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Top-Right: Canny Edges
    tr = cv2.resize(edges, (w, h))
    tr = cv2.cvtColor(tr, cv2.COLOR_GRAY2BGR)
    cv2.putText(tr, "Edges", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Bottom-Left: Masked Edges + Lines
    bl = cv2.resize(masked_edges, (w, h))
    bl = cv2.cvtColor(bl, cv2.COLOR_GRAY2BGR)
    bl_lines = cv2.resize(line_image, (w, h))
    bl = cv2.addWeighted(bl, 0.8, bl_lines, 1.0, 0)
    cv2.putText(bl, "ROI + Hough Lines", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Bottom-Right: Final Result
    br = cv2.resize(result, (w, h))
    cv2.putText(br, "Final Result", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Combine into 2x2 grid
    top_row = np.hstack((tl, tr))
    bottom_row = np.hstack((bl, br))
    grid = np.vstack((top_row, bottom_row))
    
    return grid
