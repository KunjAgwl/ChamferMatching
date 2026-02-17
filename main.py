import cv2
import numpy as np
import os

def create_template(image_path, output_filename="bucket_template.npy"):
    # 1. Read Image
    if not os.path.exists(image_path):
        print(f"Error: {image_path} not found.")
        return

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    blurred = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # 2. Preprocessing (Remove noise)
    # Gaussian blur helps remove grain so Canny finds cleaner edges
    # blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 3. Edge Detection
    # Adjust 50, 150 based on your CAD model contrast
    edges = cv2.Canny(blurred, 50, 150)

    # 4. Line Extraction (Probabilistic Hough Transform)
    # strict parameters to remove "unnecessary parts"
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi/180,
        threshold=80,       # Higher threshold = fewer, stronger lines
        minLineLength=30,   # Discard short noise lines
        maxLineGap=10       # Connect lines that are close
    )

    if lines is None:
        print("No lines found! Try lowering the threshold.")
        return

    # 5. Format Conversion for OpenFDCM
    # OpenFDCM expects a (4, N) array: [[x1...], [y1...], [x2...], [y2...]]
    # HoughLinesP returns (N, 1, 4), so we reshape and transpose.
    
    # Shape becomes (N, 4) -> [[x1, y1, x2, y2], ...]
    lines_squeeze = lines.squeeze() 
    
    # Transpose to (4, N) for OpenFDCM
    template_data = lines_squeeze.T.astype(np.float32)

    print(f"Template generated with {template_data.shape[1]} lines.")

    # 6. Visualization (Verify the template looks correct)
    vis_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    
    # Loop through columns of the (4, N) array
    for i in range(template_data.shape[1]):
        x1, y1, x2, y2 = template_data[:, i].astype(int)
        cv2.line(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Save the visualization to check manually
    cv2.imwrite("template_debug_view.png", vis_img)
    print("Saved 'template_debug_view.png' for verification.")

    # 7. Save the actual data for the matching script
    np.save(output_filename, template_data)
    print(f"Saved template data to '{output_filename}'")

if __name__ == "__main__":
    create_template("Bucket01.png")