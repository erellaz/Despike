[![DOI](https://zenodo.org/badge/github/267206772.svg)](https://doi.org/10.5281/zenodo.25130686)  
This is an algorithm to process astronomical images from a telescope. Those images typically have halos around the stars, as well as diffraction patterns due to the vanes holding the secondary mirror. The script here, to be used in Astronomical images processing software PixInsight, can remove those spikes and halos.

# Despike
Despike removes the diffraction spikes and halos of the brightest stars in a linear monochromatic master image and optionally desaturates the saturated stars. Diffraction pattern, halo, star flux and wavefront aberration are treated as a joint problem. This approach is in sharp contrast with existing solutions that attempt to treat those problems separately, neglecting crosstalk.
In our approach, about 20,000 parameters are estimated from the data to build an initial model describing the telescope optics (diffraction spike and wavefront aberrations), the halos, the noise and the sky. Then the parameters are iteratively updated using generalized nonlinear inverse theory (Tarantola, 1982). Each iteration starts from the model parameters, creates a synthetic image from those parameters through forward modeling, calculates a miss-fit between the synthetic image and the actual image, and use the nonlinear inverse solver to deduce updated model parameters from the misfit, leading to better, updated parameters fed to the next iteration. At each step the misfit is reduced. After a few iterations, the algorithm reaches a minimum, and the misfit is minimized. Then the halo, wavefront error and diffraction pattern can be modeled one last time and subtracted from the image, together or independently. 
Since the star flux is also estimated by the inversion during fitting, saturated star cores can be rebuilt either with the flux measured from the spikes or compressed & deblotted (for images destined to be delinearized). 
Developed and tested as a PixInsight script.

#  Installation
&#10003;	Copy the release (Despike.js with its README, this guide and the license) into a folder of your choice.  
&#10003;	In PixInsight, open Script › Feature Scripts…, click Add, select that folder, then click Done.  
&#10003;	The script appears as Script › BlackRig › Despike.  

OR, for auto update:

The URL to use for the PixInsight scripts automatic upload:

https://raw.githubusercontent.com/erellaz/SatelliteTrailRemover/refs/heads/main/updates/  
Note 1: the url for PixInsight updates must have a trailing slash to work (if the url is copied into a forum or a web page, those editors may automatically drop the trailing slash).

Note 2: if you try to access the second url via a browser you get a 404 error, this is an expected behavior, the same as with all other PixInsight scripts installed or updated via url.

Note 3: a script that goes into Model Builder (so the script that integrates into WBPP) cannot be signed: Signing needs a #feature-id line, while the builder explicitly forbids to have one. So all Pipeline builder scripts will show a warning “no valid signature”. The interactive scripts, however, are signed with my developer ID.

1, 2 and 3 are well documented problems all PixInsight developers have to contend with. It is up to the PixInsight Development Team to do something about it. The alternative is to copy the scripts from the GitHub repo directly (first link), but then you lose the automatic updates functionality.

#  Input data for the script
&#10003;	A linear mono master: integrated from registered subs and not stretched. RGB images are not implemented: extract the channels first and run Despike on each channel.  
&#10003;	Stars with spikes from straight spider vanes: vanes across the aperture (a 4-vane cross gives 4 spikes, also tested on 3 vanes with 6 spikes, eg: Moana telescope), each vane a single plate or a double one. Other spikes (curved vanes, a mask, internal reflections) are not modelled.  
&#10003;	The optics must be known: aperture, focal length, central obstruction (diameter ratio), pixel size (binning included) and filter bandwidth. The vane widths are not needed: they are fitted.  
&#10003;	Pixel values in PixInsight convention [0, 1], with saturated pixels at or near 1: the fits leave out the pixels at or above 0.98. Seeing estimated from unsaturated stars.  
&#10003;	Use Masters from integration, not deconvolved or noise-reduced images: their noise no longer grows with the light as the fit assumes.  

# Examples
![Example 1: Luminance Master](Despike1.png)
![Example 1: Luminance Master, zoom](Despike1-zoom.png)
![Example 2: Red Master](Despike2-zoom.png)
![Example 3: PixInsight script menu](Menu.png)

