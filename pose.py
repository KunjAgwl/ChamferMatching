import cv2
import numpy as np
import openfdcm
import time
import sys

class BucketDetector:
    def __init__(self, template_path="bucket_template.npy"):
        try:
            # Load the template (4, N) array
            self.template = np.load(template_path)
            self.templates = [self.template]
            print(f"Loaded template with {self.template.shape[1]} lines.")
        except FileNotFoundError:
            print(f"ERROR: Could not find '{template_path}'. Run your template generator first.")
            sys.exit(1)
        
        # --- TUNING PARAMETERS ---
        # depth=36 checks every 10 degrees. 
        # depth=18 checks every 20 degrees (Use 18 if still slow/crashing)
        self.depth = 36          
        
        self.coeff = 10.0        # Weight for angular cost vs distance cost
        self.scene_padding = 1.2 # Padding search area
        self.threshold = 0.45    # Match score threshold (0.3 is strict, 0.5 is loose)
        
        # Initialize OpenFDCM
        self.threadpool = openfdcm.ThreadPool()
        self.matcher = openfdcm.DefaultMatch()
        self.optimizer = openfdcm.BatchOptimize(10, self.threadpool)
        self.penalizer = openfdcm.ExponentialPenalty(tau=1.5)
        
        self.params = openfdcm.Dt3CpuParameters(
            self.depth, self.coeff, self.scene_padding, openfdcm.distance.L2
        )

    def process_frame(self, frame):
        """
        Returns: (found, x, y, theta_degrees, debug_image)
        """
        # --- STEP 1: RESIZE TO SAVE MEMORY (Crucial) ---
        target_width = 480
        height, width = frame.shape[:2]
        scale = target_width / float(width)
        
        if scale < 1.0:
            small_frame = cv2.resize(frame, (target_width, int(height * scale)))
        else:
            small_frame = frame
            scale = 1.0

        # --- STEP 2: EDGE DETECTION ---
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150) 
        
        # --- STEP 3: EXTRACT LINES ---
        # MinLineLength=30 filters out small noise
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, threshold=60, minLineLength=30, maxLineGap=10
        )

        if lines is None:
            return False, 0, 0, 0, frame

        # --- STEP 4: LIMIT LINE COUNT (Crucial) ---
        # Sort by length and keep only top 50 longest lines to save RAM
        if len(lines) > 50:
            lengths = np.sqrt((lines[:,0,2]-lines[:,0,0])**2 + (lines[:,0,3]-lines[:,0,1])**2)
            indices = np.argsort(lengths)[-50:]
            lines = lines[indices]

        # Format for OpenFDCM (4, M)
        scene = lines.squeeze().T.astype(np.float32)

        # --- STEP 5: RUN OPENFDCM ---
        try:
            featuremap = openfdcm.build_cpu_featuremap(scene, self.params, self.threadpool)
            
            search_strategy = openfdcm.DefaultSearch(
                max_tmpl_lines=self.template.shape[1], 
                max_scene_lines=scene.shape[1]
            )
            
            raw_matches = openfdcm.search(
                self.matcher, search_strategy, self.optimizer, 
                featuremap, self.templates, scene
            )
            
            penalized_matches = openfdcm.penalize(
                self.penalizer, raw_matches, openfdcm.get_template_lengths(self.templates)
            )
            
            sorted_matches = openfdcm.sort_matches(penalized_matches)
        except Exception as e:
            # Catch OpenFDCM internal errors without crashing
            print(f"FDCM Error: {e}")
            return False, 0, 0, 0, frame

        if not sorted_matches:
            return False, 0, 0, 0, frame

        best_match = sorted_matches[0]
        
        # Check threshold
        if best_match.score > self.threshold:
            return False, 0, 0, 0, frame

        # --- STEP 6: EXTRACT POSE (FIXED) ---
        # CRITICAL FIX: Make a copy of the transform matrix so it is writable
        transform = best_match.transform.copy() 
        
        # Extract rotation (top-left 2x2)
        R = transform[0:2, 0:2]
        
        # Extract translation (small image coordinates)
        dx_small, dy_small = transform[0, 2], transform[1, 2]
        
        # Calculate Angle
        theta_rad = np.arctan2(R[1, 0], R[0, 0])
        theta_deg = np.degrees(theta_rad)

        # Scale translation back to original image size
        real_x = dx_small / scale
        real_y = dy_small / scale
        
        # Update transform matrix with real coordinates for drawing
        transform[0, 2] = real_x
        transform[1, 2] = real_y

        # --- STEP 7: DRAW DEBUGGING ---
        debug_img = frame.copy()
        
        num_lines = self.template.shape[1]
        ones = np.ones((1, num_lines * 2))
        
        # Build point array
        points = np.vstack([
            np.hstack([self.template[0, :], self.template[2, :]]),
            np.hstack([self.template[1, :], self.template[3, :]]),
            ones
        ])
        
        # Apply the scaled-up transform to project template onto original image
        transformed_points = transform @ points
        
        for i in range(num_lines):
            p1 = (int(transformed_points[0, i]), int(transformed_points[1, i]))
            p2 = (int(transformed_points[0, i + num_lines]), int(transformed_points[1, i + num_lines]))
            cv2.line(debug_img, p1, p2, (0, 0, 255), 3)

        # Draw Center
        cv2.circle(debug_img, (int(real_x), int(real_y)), 5, (0, 255, 0), -1)
        # Draw Score
        cv2.putText(debug_img, f"Score: {best_match.score:.2f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return True, real_x, real_y, theta_deg, debug_img

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("Initializing Detector...")
    detector = BucketDetector("bucket_template.npy")
    
    # CHANGE THIS to your video file path
    video_path = "bucket_test.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open {video_path}")
        sys.exit(1)

    print("Processing video... Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: 
            print("End of video stream.")
            break

        start_time = time.time()
        
        # Run detection
        found, x, y, angle, debug_view = detector.process_frame(frame)
        
        # Calculate FPS
        dt = time.time() - start_time
        fps = 1.0 / dt if dt > 0 else 0

        if found:
            print(f"FPS: {fps:.1f} | FOUND: Pos({x:.0f}, {y:.0f}) Angle({angle:.0f}°)")
        else:
            print(f"FPS: {fps:.1f} | Searching...")

        cv2.imshow("SAUVC Bucket Detection", debug_view)
        
        # Wait 1ms for keypress
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()