document.addEventListener('DOMContentLoaded', function() {
    const analyzeForm = document.getElementById('analyzeForm');
    const loading = document.getElementById('loading');
    const error = document.getElementById('error');
    const errorMessage = document.getElementById('errorMessage');

    if (analyzeForm) {
        analyzeForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const url = document.getElementById('url').value.trim();
            if (!url) return;

            // Show loading, hide error
            loading.classList.remove('hidden');
            error.classList.add('hidden');

            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/x-www-form-urlencoded',
                    },
                    body: `url=${encodeURIComponent(url)}`
                });

                const data = await response.json();
                
                if (response.ok) {
                    // Redirect to results page
                    window.location.href = `/analysis/${data.post_id}`;
                } else {
                    throw new Error(data.error || 'Failed to analyze post');
                }
            } catch (err) {
                errorMessage.textContent = err.message || 'An error occurred. Please try again.';
                error.classList.remove('hidden');
            } finally {
                loading.classList.add('hidden');
            }
        });
    }
});
