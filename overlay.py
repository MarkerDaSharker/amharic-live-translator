import pygame
import time

class SubtitleOverlay:
    def __init__(self):
        pygame.init()
        # Create a transparent window
        # For simple transparency in Pygame on Windows, we can use a key color
        # or try to set the window generic.
        # However, "click-through" requires win32 api calls. 
        # For now, we'll make a borderless window at the bottom.
        
        info = pygame.display.Info()
        self.screen_width = 800 # info.current_w
        self.screen_height = info.current_h
        self.height = 200
        
        # Position at bottom
        # os.environ['SDL_VIDEO_WINDOW_POS'] = "%d,%d" % (0, self.screen_height - self.height)
        
        # self.screen = pygame.display.set_mode((self.screen_width, self.height), pygame.NOFRAME)
        self.screen = pygame.display.set_mode((800, 200), pygame.RESIZABLE)
        pygame.display.set_caption("Translation Overlay")
        # self.screen.set_alpha(None) # specialized
        
        self.font_size = 36
        try:
             # Try a font that supports Amharic/Tigrinya if possible, or standard Unicode
             # "Segoe UI" usually has good coverage on Windows.
             self.font = pygame.font.SysFont("Segoe UI", self.font_size) 
        except:
             self.font = pygame.font.SysFont("Arial", self.font_size)

        self.messages = [] # list of {"text": str, "timestamp": float, "alpha": 255}
        self.fade_duration = 20.0 # seconds
        self.running = True
        
        # Chroma key for transparency
        self.bg_color = (0, 0, 0) # Black
        # self.screen.set_colorkey(self.bg_color) 
        # Note: set_colorkey makes that color transparent, but semi-transparent text blending can be tricky.
        # We'll stick to a black background with high opacity for readability, or maybe dim.
        
        # Let's try to make the background semi-transparent using per-pixel alpha?
        # pygame.SRCALPHA needs to be passed to set_mode? No, set_mode is surface.
        # For a window, we can't easily do per-pixel alpha AND click-through without win32.
        # We will iterate: Solid background bottom bar first.
        
    def add_text(self, text):
        self.messages.append({
            "text": text,
            "timestamp": time.time(),
            "alpha": 255.0
        })

    def update(self):
        self.screen.fill(self.bg_color)
        
        current_time = time.time()
        to_remove = []
        
        # Draw messages
        # We stack them from bottom up? or top down?
        # Let's Stack bottom up.
        y_pos = self.height - 50
        
        for msg in reversed(self.messages):
            # Calculate alpha
            age = current_time - msg["timestamp"]
            if age > self.fade_duration:
                to_remove.append(msg)
                continue
            
            # Linear fade? Or stay visible then fade?
            # "fade to the words should be up for 20 seconds"
            # Maybe full opacity for 15s then fade out 5s?
            # Or linear fade 20s.
            # Let's do: Visible 15s, Fade 5s.
            if age < 15:
                alpha = 255
            else:
                fade_progress = (age - 15) / 5
                alpha = int(255 * (1 - fade_progress))
            
            if alpha <= 0:
                to_remove.append(msg)
                continue
                
            # Render text
            # Support multi-line by splitting
            lines = msg["text"].split('\n')
            
            # We want to stack lines from bottom up for this message
            # If text is "Top\nBottom", lines=["Top", "Bottom"]
            # We want "Bottom" at y_pos, then "Top" above it.
            for line in reversed(lines):
                 text_surface = self.font.render(line, True, (255, 255, 255))
                 text_surface.set_alpha(alpha)
                 
                 rect = text_surface.get_rect(center=(self.screen_width // 2, y_pos))
                 self.screen.blit(text_surface, rect)
                 
                 y_pos -= (text_surface.get_height() + 5) # Smaller gap between lines of same message
            
            y_pos -= 10 # Gap between messages
            
            if y_pos < 0:
                break # Screen full
                
        for msg in to_remove:
            self.messages.remove(msg)
            
        pygame.display.flip()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.screen_width = event.w
                self.height = event.h
                self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

    def close(self):
        pygame.quit()

if __name__ == "__main__":
    o = SubtitleOverlay()
    o.add_text("Hello World")
    while o.running:
        o.update()
        time.sleep(0.05)
