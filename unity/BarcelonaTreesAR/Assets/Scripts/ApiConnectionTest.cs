using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

// Checks once, when the scene starts, that the FastAPI server (src/api.py) is running.
// Same idea as Dolors' first example (GET /estat), but it asks our health route GET /.
public class ApiConnectionTest : MonoBehaviour
{
    // Address of the API. 127.0.0.1 means "this same computer", so it works while Unity
    // and the API run on the same PC. A phone would need the PC's IP instead.
    // It is public so that it can be changed from the Inspector without touching the code.
    public string apiBaseUrl = "http://127.0.0.1:5000";

    private void Start()
    {
        // One single check when the scene begins (not in Update, which runs every frame)
        StartCoroutine(CheckApi());
    }

    private IEnumerator CheckApi()
    {
        // Get() prepares an HTTP GET request; "using" frees it when we are done
        using (UnityWebRequest request = UnityWebRequest.Get(apiBaseUrl + "/"))
        {
            request.timeout = 10;   // give up after 10 seconds
            Debug.Log("Checking the API at " + apiBaseUrl + " ...");

            // Send the request and pause this coroutine (not the whole scene) until it finishes
            yield return request.SendWebRequest();

            if (request.result == UnityWebRequest.Result.Success)
            {
                // Expected body: {"status":"ok","species":15}
                Debug.Log("API is running. HTTP " + request.responseCode
                          + ": " + request.downloadHandler.text);
            }
            else
            {
                // HTTP code 0 means there was no answer at all: the API is probably not running
                Debug.LogError("Could not reach the API. Is python src/api.py running?"
                               + "\nHTTP code: " + request.responseCode
                               + "\nError: " + request.error);
            }
        }
    }
}
